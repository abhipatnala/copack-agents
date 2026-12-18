#!/usr/bin/env python3
"""Compile vector PDF figures (for pdflatex/Overleaf) and two-column publication paper/main.pdf.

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
<title>Coloco: Zero-Swap MicroVM Density and Phase-Aware KV Scheduling for Co-Located Coding Agents</title>
<style>
  @page {{
    size: letter;
    margin: 0.60in 0.62in 0.64in 0.62in;
    @bottom-center {{
      content: counter(page);
      font-family: "Times New Roman", Times, Georgia, serif;
      font-size: 9pt;
      color: #475569;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 9.15pt;
    line-height: 1.32;
    color: #111827;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 16pt;
    padding-bottom: 10pt;
    border-bottom: 0.75pt solid #CBD5E1;
  }}
  .title-block h1 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 16pt;
    font-weight: 700;
    line-height: 1.24;
    color: #0F172A;
    margin: 0 0 8pt 0;
  }}
  .author {{
    font-size: 10.5pt;
    font-weight: 600;
    color: #1E293B;
    margin: 0;
  }}
  .affil {{
    font-size: 9pt;
    color: #475569;
    margin: 3pt 0 0 0;
  }}
  .columns {{
    column-count: 2;
    column-gap: 0.28in;
  }}
  .abstract {{
    margin: 0 0 11pt 0;
    padding: 0 0 8pt 0;
    border-bottom: 0.6pt solid #E2E8F0;
    font-size: 8.9pt;
    line-height: 1.33;
    break-inside: avoid;
  }}
  .abstract-title {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 9pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    color: #0F172A;
    margin-bottom: 4pt;
  }}
  h2 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 10.6pt;
    font-weight: 700;
    color: #0F172A;
    margin: 12pt 0 5pt 0;
    break-after: avoid;
  }}
  h3 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 9.4pt;
    font-weight: 700;
    color: #1E293B;
    margin: 9pt 0 3.5pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 6.5pt 0;
    text-indent: 0;
  }}
  ul, ol {{
    margin: 2pt 0 7pt 0;
    padding-left: 14pt;
  }}
  li {{
    margin-bottom: 3.5pt;
  }}
  code {{
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 8pt;
    color: #0F172A;
  }}
  .eq-block {{
    margin: 7pt 0;
    padding: 5pt 6pt;
    font-family: "Times New Roman", Times, serif;
    font-size: 9pt;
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
  .eq-num {{ font-size: 8.5pt; color: #334155; }}
  .prop {{
    margin: 7pt 0 5pt 0;
    padding: 6pt 8pt;
    border-left: 2pt solid #334155;
    background: #F8FAFC;
    font-size: 8.9pt;
    break-inside: avoid;
  }}
  .proof {{
    margin: 0 0 7pt 0;
    font-size: 8.9pt;
  }}
  .span-all {{
    column-span: all;
    margin: 10pt 0 11pt 0;
    break-inside: avoid;
  }}
  .fig-box {{
    padding: 2pt 0;
    background: #FFFFFF;
    break-inside: avoid;
  }}
  .caption {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 8.1pt;
    line-height: 1.32;
    color: #334155;
    margin-top: 5pt;
    text-align: left;
  }}
  .caption b {{ color: #0F172A; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 7.3pt;
    margin: 4pt 0 6pt 0;
    break-inside: avoid;
  }}
  .tbl-wrap {{
    margin: 7pt 0 9pt 0;
    break-inside: avoid;
  }}
  .tbl-cap {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 8.1pt;
    color: #1E293B;
    margin-bottom: 4pt;
    text-align: left;
  }}
  th {{
    text-align: right;
    padding: 3.2pt 3.5pt;
    border-top: 1.2pt solid #0F172A;
    border-bottom: 0.75pt solid #475569;
    font-weight: 700;
    color: #0F172A;
    white-space: nowrap;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  td {{
    text-align: right;
    padding: 2.5pt 3.5pt;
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
    padding-top: 3.5pt;
    padding-bottom: 2.5pt;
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
    font-size: 7pt;
    color: #475569;
    margin-top: 3pt;
    text-align: left;
  }}
  .refs {{
    font-size: 8pt;
    line-height: 1.3;
    padding-left: 16pt;
  }}
  .refs li {{
    margin-bottom: 3pt;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1>Coloco: Zero-Swap MicroVM Density and Phase-Aware KV Scheduling<br>for Co-Located Coding Agents</h1>
  <p class="author">Avinash Patnala</p>
  <p class="affil">Independent Researcher &nbsp;&middot;&nbsp; Coloco <code>v0.0.1</code></p>
</div>

<div class="columns">

  <div class="abstract">
    <div class="abstract-title">Abstract</div>
    Developers are starting to run dozens or hundreds of stateful coding agents locally alongside an open-weights LLM on a single machine, such as a unified-memory workstation or a single-GPU Linux server. When sandbox containers or microVMs share one tight RAM pool and one local NVMe drive with an LLM&rsquo;s KV cache, stock Linux and stock <code>vLLM 0.35.0</code> fail in three distinct ways. First, Linux swap keeps idle microVMs alive as host processes, pinning non-swappable page tables and KVM slab metadata in RAM; inside a strict 5.0&nbsp;GiB cgroup&nbsp;v2 cap, even 32&nbsp;GiB of NVMe swap runs out of memory at <i>N</i>&nbsp;=&nbsp;905 calibrated VMs because kernel metadata alone reaches 2.81&nbsp;GiB (56.1% of the cap). Second, <code>vLLM</code>&rsquo;s LRU offload policy ignores agent execution state, while sizing its CPU staging buffer below 1.25&times; a single prompt&rsquo;s KV footprint slows NVMe reload to 0.79&times;&ndash;0.87&times; of cold prefill. Third, <code>vLLM</code>&rsquo;s static priority queue never re-ages waiting requests, so shortest-prefill-first scheduling starves long-context Turn-0 agents under mixed workloads (12/13 complex agents timed out at <i>N</i>&nbsp;=&nbsp;96).
    <br><br>
    We present Coloco (<code>v0.0.1</code>), an open-source scheduler that coordinates zero-swap microVM reclamation, tiered KV eviction, request priority, and NVMe I/O without turn-count hints or concurrency caps. Under memory pressure, Coloco writes only dirty 4&nbsp;KiB guest pages to a sparse NVMe delta file and exits the idle VM process completely, faulting back touched pages via a C11 <code>userfaultfd</code> pager using <code>O_DIRECT</code>. Live agent phases (<code>CLOSED</code>, <code>IDLE</code>, <code>THINKING</code>, <code>ACTING</code>) are shared with <code>vLLM</code> over a 64-byte lock-free shared-memory table, where <code>CLOSED</code> is emitted strictly on sandbox teardown. A self-adapting eviction policy (<code>auto_belady</code>) tracks live queue depth and tool times, while Virtual Finish Time (VFT) deadlines prevent Turn-0 starvation inside <code>vLLM</code>&rsquo;s static priority queue. On GCP nested-KVM and NVIDIA L4 instances, Coloco packs 1,024/1,024 calibrated C microVMs (512&nbsp;GiB nominal) and 512/512 Python&nbsp;3.14 microVMs in 5.0&nbsp;GiB RAM with zero OOMs and zero swap; cuts <code>Qwen2.5-Coder-14B-AWQ</code> makespan by 19.3% and median TTFT by 4.10&times;; and on a randomized heterogeneous coding fleet holding the sandbox runtime identical, improves makespan by 13.2%, decode throughput by 21.4%, KV hit rate by 13.6 percentage points (70.1% vs. 56.5%), and NVMe reads by 28.3% at <i>N</i>&nbsp;=&nbsp;48, while completing 96/96 agents with zero timeouts at <i>N</i>&nbsp;=&nbsp;96. At <i>N</i>&nbsp;=&nbsp;96, our measurements also pinpoint a remaining structural wall: because stock <code>vLLM</code> pins its CPU KV buffer statically at startup, KV hit rate drops to 28.7% once live KV exceeds 3.0&nbsp;GiB, motivating dynamic slab-based RAM sharing between KV cache and sandboxes.
  </div>

  <h2>1. Introduction</h2>
  <p>Coding agents spend very little of their wall-clock lifetime actually computing on the CPU or GPU. A typical agent loops through three phases: waiting on an LLM to prefill and extend a multi-kilotoken repository context (<i>thinking</i>), running local tools such as <code>git</code>, linters, compilers, or <code>pytest</code> inside an isolated sandbox (<i>acting</i>), and sitting idle between turns awaiting CI checks or user feedback (<i>idle</i>). In cloud deployments, LLM serving clusters and sandbox fleets run on separate pools of machines. On a single developer workstation or local AI appliance, such as an NVIDIA DGX Spark, an AMD Strix Halo system, an Apple Silicon laptop, or a single-GPU Linux box, both workloads have to share one physical memory pool and one local NVMe SSD.</p>
  <p>Running both halves on one machine looks straightforward until concurrency rises past a few dozen agents. Because the OS kernel knows nothing about LLM prefix caches and the inference engine knows nothing about sandbox lifecycles, their default policies work against each other. As we scale up on real Linux&nbsp;7.0/KVM and <code>vLLM 0.35.0</code> hosts, three bottlenecks appear in sequence: first, Linux swap fails to keep memory bounded once kernel metadata from hundreds of idle microVMs eats the RAM budget; second, <code>vLLM</code>&rsquo;s LRU eviction and undersized CPU staging buffers turn NVMe KV offloading into a read storm; and third, prioritizing short turns to free sandbox memory early starves long-horizon agents stuck in <code>vLLM</code>&rsquo;s static priority queue.</p>
  <p>This paper describes Coloco (<code>v0.0.1</code>), a prototype scheduler built to study and solve these interactions on one machine. Rather than modifying the Linux kernel or patching <code>vLLM</code>&rsquo;s core attention engine, Coloco works through documented Linux interfaces (<code>cgroup v2</code>, <code>userfaultfd</code>, <code>O_DIRECT</code>, <code>mmap</code>) and <code>vLLM 0.35.0</code>&rsquo;s pluggable offloading policy and native priority queue. We deliberately exclude future-knowledge hints (such as remaining turn counts or idle duration predictions) and artificial concurrency caps so that every policy decision relies strictly on signals observable in production: per-process <code>VmRSS</code>, Linux Pressure Stall Information (PSI), prompt length, <code>vLLM</code> Prometheus metrics, and explicit sandbox destruction.</p>
  <p>We evaluate Coloco on Google Cloud Platform (GCP) nested-KVM and NVIDIA L4 GPU instances across microVM density sweeps, live <code>Qwen2.5-Coder</code> 7B and 14B-AWQ KV-cache benchmarks, uniform real-repository coding-agent scaling, and a randomized heterogeneous coding fleet that holds the sandbox runtime identical between our scheduler and a stock LRU+FCFS baseline. Beyond quantifying where Coloco helps, we also report where it hits a wall: at <i>N</i>&nbsp;=&nbsp;96 simultaneous mixed agents, <code>vLLM</code>&rsquo;s startup-pinned 3.0&nbsp;GiB CPU KV buffer cannot expand by borrowing idle RAM from the sandbox cgroup, causing KV hit rate to drop from 70.1% to 28.7%. We conclude with a concrete slab-based design to address that limitation in future work.</p>

  <h2>2. What Breaks on One Machine</h2>
  <p>Before describing Coloco&rsquo;s design, we measure the three concrete failure modes that occur when stock Linux and stock <code>vLLM 0.35.0</code> host dense coding-agent fleets.</p>

  <h3>2.1 Kernel Metadata Exhausts RAM Under Linux Swap</h3>
  <p>Firecracker microVMs&nbsp;[1] provide strong isolation and fast startup when forked from a shared golden snapshot&nbsp;[2]. Initially, read-only guest kernel and runtime pages are shared across VMs via Copy-on-Write. As agents build AST indexes, load Python packages, or run test suites, private dirty pages quickly fill a tight RAM cap (such as 5.0&nbsp;GiB inside a <code>cgroup v2</code> slice).</p>
  <p>The natural OS fallback is NVMe swap. Linux swap can page out anonymous guest memory, yet every idle microVM remains a live host process holding open file descriptors, KVM MMU shadow structures, host page tables (<code>pagetables</code>), and VFS/slab caches (<code>slab</code>). None of that kernel metadata is swappable, and cgroup&nbsp;v2 bills all of it against <code>memory.current</code>. In our calibrated Firecracker density test (&sect;5.1), non-swappable kernel memory grows linearly at roughly 3.18&nbsp;MiB per live VM. Even with 32&nbsp;GiB of fast NVMe swap available, kernel metadata alone reaches 2.81&nbsp;GiB (56.1% of the 5.0&nbsp;GiB cap) by <i>N</i>&nbsp;=&nbsp;905, leaving too little memory for active working sets and triggering kernel OOM kills.</p>

  <h3>2.2 Phase-Blind KV Eviction and the Staging-Buffer Cliff</h3>
  <p>Multi-turn coding agents repeatedly send long, monotonically growing repository prefixes. <code>vLLM 0.35.0</code>&rsquo;s <code>OffloadingConnector</code> (<code>TieringOffloadingSpec</code>) extends GPU PagedAttention&nbsp;[3] with a pinned CPU RAM staging tier backed by filesystem NVMe blocks. Two pathologies emerge under multi-agent load.</p>
  <p>First, default LRU eviction cannot distinguish a KV block belonging to an agent whose sandbox was just destroyed from a block belonging to an agent finishing a one-second <code>pytest</code> run. Worse, as we show in Section&nbsp;5.2, the right eviction preference between <code>THINKING</code> (queued for the GPU) and <code>ACTING</code> (running a local tool) flips depending on queue depth: when the GPU queue is short (7B model), queued <code>THINKING</code> agents will need their KV blocks sooner than <code>ACTING</code> agents; when the queue is deep (14B model with priority scheduling), heavy queued <code>THINKING</code> requests sit behind many short turns, so evicting them preserves KV for short <code>ACTING</code> agents about to jump ahead. Any static rule works on one model and hurts the other.</p>
  <p>Second, <code>vLLM</code>&rsquo;s tiered reload path exhibits a sharp <i>staging-buffer cliff</i>. For <code>Qwen2.5-Coder-14B-Instruct-AWQ</code> (40 layers, 8 KV heads, 128 head dim, roughly 192&nbsp;KiB/token in FP16), a single 24,576-token prompt occupies 4.50&nbsp;GiB of KV state. When <code>cpu_bytes_to_use</code> is set to 2.0&nbsp;GiB (smaller than one prompt), loading later chunks of a prompt from NVMe evicts earlier chunks of the <i>same</i> prompt before prefill can begin. On an NVIDIA L4, reload latency degrades to 13.46&nbsp;s (0.79&times; vs. 10.58&nbsp;s cold prefill) at 16k tokens and 19.96&nbsp;s (0.87&times; vs. 17.38&nbsp;s cold) at 24k tokens. Increasing the CPU buffer to 6.0&nbsp;GiB (&ge;&nbsp;1.25&times; single-prompt KV) removes the thrashing and restores 2.60&times;&ndash;2.85&times; reload speedups (4.09&nbsp;s and 6.01&nbsp;s).</p>

  <h3>2.3 Static Priority Queues Starve Long Turn-0 Agents</h3>
  <p>Developer workloads are rarely uniform. A single host often mixes brief 2&ndash;3 turn edits (1.5k&ndash;3.5k tokens) with long 8&ndash;12 turn debugging sessions (10k&ndash;22k tokens). Scheduling shorter prompts first (SRPF) drains small tasks rapidly, which also releases their sandbox RAM and KV blocks early.</p>
  <p>However, <code>vLLM</code>&rsquo;s native <code>--scheduling-policy priority</code> queue assigns each request a static integer at submission time and never re-ages waiting requests inside the scheduler. Client-side aging can only adjust a request&rsquo;s priority <i>between</i> turns, not while Turn&nbsp;0 is stuck waiting in the server queue. In our <i>N</i>&nbsp;=&nbsp;96 heterogeneous stress test (&sect;5.4), 79 short and medium agents continuously submitted low-priority-number turns ahead of 13 long-context agents, starving 12 of the 13 complex agents past our 300&nbsp;s HTTP socket timeout.</p>

  <div class="span-all">
    <div class="fig-box">
      {fig1}
      <div class="caption"><b>Figure 1:</b> Architecture of Coloco (<code>v0.0.1</code>) on a single host. The sandbox coordinator and <code>vLLM 0.35.0</code> share live lifecycle state through <code>PhaseMapSHM</code> and coordinate NVMe access through <code>NVMeIOGate</code>, while <code>PrioritySchedulerHelper</code> assigns starvation-free Virtual Finish Time deadlines and per-agent HMAC <code>cache_salt</code> tokens.</div>
    </div>
  </div>

  <h2>3. Design of Coloco (<code>v0.0.1</code>)</h2>
  <p>Figure&nbsp;1 shows how Coloco coordinates the sandbox pool, the inference engine, and the shared NVMe drive. Each mechanism targets one of the bottlenecks measured in Section&nbsp;2.</p>

  <h3>3.1 Zero-Swap MicroVM Freezing and On-Demand Paging</h3>
  <p>To eliminate non-swappable kernel metadata growth, Coloco replaces OS swap with explicit freeze-and-exit reclamation inside a strict <code>memory.swap.max = 0</code> cgroup&nbsp;v2 slice. Every agent sandbox moves through four states (<code>COLD</code>, <code>HOT</code>, <code>TRIMMED</code>, <code>FROZEN</code>) protected by a per-agent <code>BUSY</code> lock so an active tool execution is never interrupted. All microVMs fork from one pre-booted read-only golden snapshot (<code>mem.golden</code> paired with an XFS <code>reflink</code> CoW rootfs), with fresh entropy injected via Firecracker&rsquo;s <code>PUT /entropy</code> endpoint so siblings never share CSPRNG state.</p>
  <p>When live sandbox memory crosses the watermark, a background reaper picks victims strictly by phase (<code>IDLE</code> before <code>THINKING</code>, LRU within phase). Instead of paging out memory through the kernel swapper, the coordinator asks Firecracker for an incremental dirty-page diff, merges only changed 4&nbsp;KiB pages into the agent&rsquo;s sparse <code>mem.delta</code> file and 1-bit/page <code>dirty.bm</code> bitmap, flushes bitmap (<code>msync</code>) and data (<code>fdatasync</code>), and kills the idle Firecracker process outright. Once exited, a frozen agent consumes zero guest RAM and zero kernel page tables.</p>
  <p>Four small C11 helpers handle the memory and paging hot paths while keeping the Python coordinator under 32&nbsp;MiB RSS:</p>
  <ul>
    <li><code>uffd_daemon</code> intercepts guest memory faults via Linux <code>userfaultfd</code>&nbsp;[13], checks <code>dirty.bm</code>, and serves each touched page using <code>O_DIRECT</code> from either <code>mem.delta</code> or shared <code>mem.golden</code>. Bypassing the Linux page cache ensures restored VMs do not bloat the host file cache inside the cgroup. To amortize QD=1 random NVMe reads, the pager supports 32&nbsp;KiB same-layer fault clustering, <code>UFFDIO_ZEROPAGE</code> injection for zero pages, and demand-first background prefetching of pages recorded in a per-agent hot bitmap (<code>hot.bm</code>), paused whenever the LLM is reading KV blocks.</li>
    <li><code>merge_diff</code> walks Firecracker&rsquo;s sparse diff using <code>SEEK_DATA</code> and <code>SEEK_HOLE</code>, copying only dirty extents into <code>mem.delta</code>. Passing <code>--direct</code> uses a 2&nbsp;MiB aligned <code>O_DIRECT</code> buffer so diff merges can run inside the sandbox cgroup without inflating page cache.</li>
    <li><code>pagemap_trim</code> inspects <code>/proc/&lt;pid&gt;/pagemap</code> and calls <code>process_madvise(MADV_PAGEOUT)</code> on clean file-backed shadow pages along with <code>POSIX_FADV_DONTNEED</code> (<code>--drop-shadow</code>).</li>
    <li><code>memtouch_vsock</code> runs inside calibration microVMs over <code>AF_VSOCK</code> to verify per-page <code>splitmix64</code> checksums across freeze/thaw cycles and <code>getrandom()</code> uniqueness across forks.</li>
  </ul>
  <p>To prevent transient tool bursts (such as parallel <code>pytest</code> forks) from pushing the cgroup into OOM under high concurrency, Coloco enforces a hard admission invariant. A sandbox is admitted or woken only when</p>
  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body"><i>M</i><sub>cur</sub> + <i>M</i><sub>inflight</sub> + <i>M</i><sub>burst</sub> + <i>r&#770;</i><sub><i>i</i></sub> &nbsp;&le;&nbsp; &alpha;(PSI) &middot; <i>M</i><sub>max</sub></div>
      <div class="eq-num">(1)</div>
    </div>
  </div>
  <p>where <i>r&#770;</i><sub><i>i</i></sub> is the agent&rsquo;s observed <code>VmRSS</code> (or running EWMA before its first run), <i>M</i><sub>burst</sub> reserves transient memory during subprocess tool execution, and &alpha;(PSI)&nbsp;&isin;&nbsp;[0.78,&nbsp;0.90] tightens automatically when Linux cgroup&nbsp;v2 <code>memory.pressure</code>&nbsp;[12] reports memory stalls. Waiting callers block on a condition variable until an eviction or sandbox destroy frees space, rather than ever exceeding <i>M</i><sub>max</sub>.</p>

  <h3>3.2 Lock-Free Phase Plane and <code>auto_belady</code> Eviction</h3>
  <p>Sharing sandbox state via periodic JSON files causes polling lag and stale phase reads. Coloco instead maps a lock-free shared-memory table (<code>PhaseMapSHM</code>) into both the sandbox coordinator and the <code>vLLM</code> process: a 64-byte header carrying global queue-wait EWMA <i>W</i><sub><i>q</i></sub>, tool-duration EWMA <i>T</i><sub>tool</sub>, and scheduler flags, followed by 64-byte per-agent slots guarded by even/odd seqlocks.</p>
  <p>A subtle real-world question is how a scheduler knows an agent has finished its task so its KV cache can be evicted immediately. Speculative silence timers or <code>finish_reason</code> heuristics misclassify agents paused for slow CI runs or human review. Coloco therefore emits <code>PHASE_CLOSED</code> (evicted ahead of <code>IDLE</code>) <i>only</i> on explicit sandbox destruction (<code>destroy_agent()</code>), guaranteeing zero false evictions of live sessions.</p>
  <p>Inside <code>vLLM 0.35.0</code>, <code>VLLMPhaseAwareCachePolicy</code> subclasses <code>LRUCachePolicy</code> and approximates B&eacute;l&aacute;dy&rsquo;s MIN&nbsp;[7] by estimating each block owner&rsquo;s expected time to next reuse (ETA) from <code>PhaseMapSHM</code>:</p>
  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body">
        ETA(<code>CLOSED</code>) = +&infin;, &nbsp; ETA(<code>IDLE</code>) = 10<sup>6</sup><br>
        ETA(<code>THINKING</code>, <i>i</i>) = <i>W</i><sub><i>q</i></sub> &middot; clamp(&tau;<sub><i>i</i></sub> / 1024, 0.25, 3.0) &nbsp;(if priority on)<br>
        ETA(<code>ACTING</code>, <i>i</i>) = max(0, <i>t&#770;</i><sub><i>i</i></sub> &minus; &Delta;<i>t</i><sub><i>i</i></sub>) + ETA(<code>THINKING</code>, <i>i</i>)
      </div>
      <div class="eq-num">(2)</div>
    </div>
  </div>
  <p>where &tau;<sub><i>i</i></sub> is the prompt token delta, <i>t&#770;</i><sub><i>i</i></sub> is the agent&rsquo;s observed tool-duration EWMA, and &Delta;<i>t</i><sub><i>i</i></sub> is elapsed time in the current tool call. When <i>W</i><sub><i>q</i></sub> is small (7B), <code>ACTING</code> agents naturally have larger ETA than <code>THINKING</code> agents and evict first; when <i>W</i><sub><i>q</i></sub> is large (14B with priority), heavy <code>THINKING</code> agents receive a larger ETA than short <code>ACTING</code> agents, automatically inverting eviction order without manual tuning. Blocks referenced by two or more agents are protected as shared, and blocks under active transfer leases are never evicted.</p>

  <h3>3.3 Virtual Finish Time Priority and <code>cache_salt</code> Isolation</h3>
  <p>To retain the latency and memory-drain benefits of shortest-prefill-first scheduling while preventing Turn-0 starvation in <code>vLLM</code>&rsquo;s static priority queue, <code>PrioritySchedulerHelper</code> adapts fair-queueing Virtual Finish Time&nbsp;[9, 10]. Anchoring every request to monotonic milliseconds since startup, <i>e</i>(<i>t</i>)&nbsp;=&nbsp;1000(<i>t</i>&nbsp;&minus;&nbsp;<i>t</i><sub>0</sub>), the integer priority passed to <code>vLLM</code> (smaller values run first) is:</p>
  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body"><i>P</i>(<i>i</i>, <i>t</i>) = round(&nbsp;<i>e</i>(<i>t</i>) + min(<i>S</i><sub>max</sub>, (&tau;<sub><i>i</i></sub>/1000)&middot;<i>w</i><sub>srpf</sub>) &minus; <i>B</i><sub>warm</sub>&middot;&#x1D7D9;[turn<sub><i>i</i></sub>&gt;0] &minus; <i>A</i>(<i>i</i>)&nbsp;)</div>
      <div class="eq-num">(3)</div>
    </div>
  </div>
  <p>By default, <i>w</i><sub>srpf</sub>&nbsp;=&nbsp;2000&nbsp;ms/1k&nbsp;tok, <i>S</i><sub>max</sub>&nbsp;=&nbsp;20,000&nbsp;ms, <i>B</i><sub>warm</sub>&nbsp;=&nbsp;5000&nbsp;ms, and prior-deferral credit <i>A</i>(<i>i</i>)&nbsp;&le;&nbsp;25,000&nbsp;ms. On Turn&nbsp;0, &tau;<sub><i>i</i></sub> equals the full cold prompt length; on subsequent turns (turn<sub><i>i</i></sub>&nbsp;&gt;&nbsp;0), &tau;<sub><i>i</i></sub> counts only the newly appended tool output and <i>B</i><sub>warm</sub> gives warm conversations a modest affinity boost so their KV blocks are reused before eviction.</p>

  <div class="prop">
    <b>Proposition 1 (Bounded Deferral Without In-Queue Aging).</b>
    Let request <i>r</i> enter <code>vLLM</code>&rsquo;s static priority queue at time <i>t</i><sub><i>r</i></sub> with priority <i>P</i>(<i>r</i>,&nbsp;<i>t</i><sub><i>r</i></sub>)&nbsp;&le;&nbsp;<i>e</i>(<i>t</i><sub><i>r</i></sub>)&nbsp;+&nbsp;<i>S</i><sub>max</sub>. Under Eq.&nbsp;(3), no request <i>r&prime;</i> arriving at <i>t&prime;</i>&nbsp;&gt;&nbsp;<i>t</i><sub><i>r</i></sub>&nbsp;+&nbsp;(<i>S</i><sub>max</sub>&nbsp;+&nbsp;<i>B</i><sub>warm</sub>&nbsp;+&nbsp;<i>A</i><sub>max</sub>)/1000 can receive a smaller priority integer than <i>r</i>.
  </div>
  <p class="proof"><i>Proof.</i> Any arrival <i>r&prime;</i> at time <i>t&prime;</i> satisfies <i>P</i>(<i>r&prime;</i>,&nbsp;<i>t&prime;</i>)&nbsp;&ge;&nbsp;<i>e</i>(<i>t&prime;</i>)&nbsp;&minus;&nbsp;<i>B</i><sub>warm</sub>&nbsp;&minus;&nbsp;<i>A</i><sub>max</sub>. Therefore <i>P</i>(<i>r&prime;</i>,&nbsp;<i>t&prime;</i>)&nbsp;&gt;&nbsp;<i>P</i>(<i>r</i>,&nbsp;<i>t</i><sub><i>r</i></sub>) whenever <i>e</i>(<i>t&prime;</i>)&nbsp;&minus;&nbsp;<i>e</i>(<i>t</i><sub><i>r</i></sub>)&nbsp;&gt;&nbsp;<i>S</i><sub>max</sub>&nbsp;+&nbsp;<i>B</i><sub>warm</sub>&nbsp;+&nbsp;<i>A</i><sub>max</sub>. Since <i>e</i>(<i>t</i>) advances at 1000&nbsp;units/s while <i>P</i>(<i>r</i>,&nbsp;<i>t</i><sub><i>r</i></sub>) remains fixed in the queue, only a finite window of subsequent arrivals can cut ahead of <i>r</i>, ensuring bounded deferral and zero starvation. &#x25A1;</p>
  <p>Because co-located agents may operate on distinct tenants or private codebases, <code>CacheSaltRegistry</code> derives a 128-bit per-agent salt HMAC-SHA256(<i>K</i><sub>master</sub>,&nbsp;<code>agent_id</code>)[:16] and overwrites any caller-provided <code>cache_salt</code> before dispatching to <code>vLLM</code>, blocking cross-agent prefix timing probes.</p>

  <h3>3.4 Shared NVMe Coordination and Configuration Checks</h3>
  <p>Background sandbox checkpoints and foreground <code>vLLM</code> KV reloads share the same NVMe SSD. <code>NVMeIOGate</code> exposes a 64-byte shared-memory atomic counter (<code>active_kv_reads</code>) incremented when an inference request begins prefill and decremented as soon as the first token streams back. Both <code>merge_diff</code> and <code>uffd_daemon</code> prefetching check this counter and yield while <code>vLLM</code> is loading KV blocks. To prevent unbounded SSD growth from evicted KV files, <code>NVMeKVGarbageCollector</code> sweeps oldest block files whenever disk usage crosses 70% (down to 55%), sparing files younger than 60&nbsp;s. Finally, the <code>coloc-sandbox</code> CLI validates <code>vLLM</code> configs against the 1.25&times; staging-buffer cliff (<code>gen-vllm-config</code>) and checks host prerequisites (<code>doctor</code>), including warning against XFS <code>-o discard</code> mounts that cause 4&nbsp;KiB TRIM stalls on sparse delta files.</p>

  <h2>4. Implementation and Experimental Setup</h2>
  <p>Coloco (<code>v0.0.1</code>) consists of a Python&nbsp;3.11+ standard-library package (<code>coloc_sandbox/</code>, ~2,800&nbsp;LOC, zero third-party runtime dependencies) and four C11 helpers (<code>csrc/</code>, ~1,600&nbsp;LOC) compiled with <code>-O2 -Wall -Wextra -Werror</code>. Twenty-one unit tests cover admission limits, VFT bounded deferral, <code>auto_belady</code> regime inversion, <code>PhaseMapSHM</code> concurrency, staging-cliff rejection, and HMAC salt enforcement.</p>
  <p>Because GCP&rsquo;s L4 GPU instances do not expose nested <code>/dev/kvm</code>, we ran our experiments across two dedicated GCP machines (deleting each VM right after downloading its CSV/JSON logs):</p>
  <ol>
    <li><b>Nested-KVM Host (<code>n2-standard-32</code>):</b> 32 Ice Lake vCPUs, Linux <code>7.0.0-1021-gcp</code>, 4&times;375&nbsp;GB Local NVMe RAID-0 formatted XFS (<code>reflink=1 -o noatime</code>), Firecracker, and strict 5.0&nbsp;GiB / 10.0&nbsp;GiB zero-swap cgroup&nbsp;v2 limits.</li>
    <li><b>Single-GPU Host (<code>g2-standard-8</code> / <code>12</code>):</b> 1&times; NVIDIA L4 (24&nbsp;GB VRAM, 72&nbsp;W TDP), 8&ndash;12 vCPUs, 32&ndash;48&nbsp;GB RAM, 375&nbsp;GB Local NVMe SSD, running live <code>vLLM 0.35.0</code> serving <code>Qwen/Qwen2.5-Coder-7B-Instruct</code> and <code>Qwen/Qwen2.5-Coder-14B-Instruct-AWQ</code>&nbsp;[11]. For co-located coding-agent tests on the L4 host, agents run as OS-process sandboxes cloning four real open-source Python repositories (<code>click</code>, <code>flask</code>, <code>httpx</code>, <code>requests</code>), building AST/symbol indexes, applying patches, and running <code>git status</code> and <code>pytest</code> inside a strict 3.0&nbsp;GiB zero-swap cgroup&nbsp;v2 alongside a 3.0&nbsp;GiB CPU KV pool (6.0&nbsp;GiB combined).</li>
  </ol>
  <p>Every co-located GPU benchmark reported below runs without artificial concurrency caps, without turn-count oracles, with strict per-agent <code>cache_salt</code> isolation, with 1.0&nbsp;s mid-run cgroup kernel-memory peak sampling (rather than post-teardown readings), and with ground-truth KV cache hit rates scraped directly from <code>vLLM</code>&rsquo;s Prometheus <code>/metrics</code> endpoint.</p>

  <h2>5. Evaluation</h2>
  <p>We structure our evaluation around four questions: (1)&nbsp;how many stateful microVMs fit inside a strict 5.0&nbsp;GiB zero-swap budget compared to Linux swap; (2)&nbsp;how well <code>auto_belady</code> adapts across 7B and 14B-AWQ models; (3)&nbsp;how far real multi-turn coding agents scale alongside live <code>vLLM</code>; and (4)&nbsp;what pure scheduler gains Coloco delivers on a randomized heterogeneous fleet when the sandbox runtime is held identical.</p>

  <h3>5.1 Q1: Firecracker Density and Co-Located Traces</h3>
  <p>Before running large density sweeps, we checked memory integrity and entropy hygiene across 25 consecutive freeze/thaw cycles using <code>memtouch_vsock</code>. All backends (<code>file</code>, base <code>uffd</code>, and clustered <code>uffd</code> coalescing 668,490 pages) passed 100% of <code>splitmix64</code> page checksums (<code>OK 131072 81575 42</code>) with 86.2&nbsp;ms median wake latency (clustered <code>uffd</code>) and distinct <code>getrandom()</code> outputs across forked siblings.</p>

  <div class="tbl-wrap">
    <div class="tbl-cap"><b>Table 1:</b> Firecracker density inside a strict 5.0&nbsp;GiB RAM cap (<code>n2-standard-32</code>, nested KVM).</div>
    <table>
      <thead>
        <tr><th>Configuration</th><th>VMs OK</th><th>OOM</th><th>Peak RAM</th><th>Kern</th><th>SSD</th><th>Wake p50</th></tr>
      </thead>
      <tbody>
        <tr class="subhdr"><td colspan="7">Calibrated C MicroVMs (Target N = 1,024 = 512 GiB nominal)</td></tr>
        <tr><td>No-swap unique</td><td>11</td><td>13</td><td>5,120M</td><td>&mdash;</td><td>&mdash;</td><td>2,800 ms</td></tr>
        <tr><td>No-swap golden</td><td>128</td><td>6</td><td>5,120M</td><td>391M</td><td>&mdash;</td><td>39.8 ms</td></tr>
        <tr><td>8 GiB swap golden</td><td>320</td><td>5</td><td>5,120M</td><td>1,009M</td><td>&mdash;</td><td>44.6 ms</td></tr>
        <tr class="warn"><td>32 GiB swap golden</td><td>904</td><td>7</td><td>5,120M</td><td><b>2,873M</b></td><td>&mdash;</td><td>50.9 ms</td></tr>
        <tr><td>Coloco base <code>uffd</code></td><td><b>1,024</b></td><td><b>0</b></td><td><b>4,536M</b></td><td><b>256M</b></td><td>40.58G</td><td>369.9 ms</td></tr>
        <tr class="hl"><td>Coloco clustered</td><td>1,024</td><td>0</td><td>4,674M</td><td>266M</td><td>37.53G</td><td>676.5 ms</td></tr>
        <tr class="subhdr"><td colspan="7">Real Alpine Python 3.14 MicroVMs (Target N = 512)</td></tr>
        <tr><td>No-swap unique</td><td>32</td><td>6</td><td>5,120M</td><td>46M</td><td>&mdash;</td><td>1,390 ms</td></tr>
        <tr><td>No-swap golden</td><td>119</td><td>1</td><td>5,120M</td><td>206M</td><td>&mdash;</td><td>61.1 ms</td></tr>
        <tr><td>8 GiB swap golden</td><td>312</td><td>7</td><td>5,120M</td><td>527M</td><td>&mdash;</td><td>66.0 ms</td></tr>
        <tr><td>Coloco base <code>uffd</code></td><td><b>512</b></td><td><b>0</b></td><td><b>3,758M</b></td><td>155M</td><td>24.65G</td><td>223.2 ms</td></tr>
        <tr class="hl"><td>Coloco clustered</td><td>512</td><td>0</td><td>4,271M</td><td>131M</td><td>18.40G</td><td>185.7 ms</td></tr>
      </tbody>
    </table>
  </div>

  <p>Table&nbsp;1 and Figure&nbsp;2 present the 5.0&nbsp;GiB density results. Without swap, golden snapshots reach 128 calibrated C VMs and 119 Python&nbsp;3.14 VMs before OOM. Adding 8&nbsp;GiB or 32&nbsp;GiB of NVMe swap delays failure to <i>N</i>&nbsp;=&nbsp;320 and <i>N</i>&nbsp;=&nbsp;904 respectively, where kernel page tables and KVM slab consume 1.01&nbsp;GiB and 2.81&nbsp;GiB (56.1% of RAM). By exiting idle VMs, Coloco packs all 1,024/1,024 calibrated C VMs (100/100 checksum spot-checks passed) and all 512/512 real Python&nbsp;3.14 VMs (64/64 verified) with zero OOMs, zero swap, and flat kernel memory (256&ndash;266&nbsp;MiB, 11.2&times; lower than 32&nbsp;GiB swap). On Python&nbsp;3.14, fault clustering and hot-set prefetching cut median wake latency to 185.7&nbsp;ms, reduce SSD delta usage to 18.40&nbsp;GiB (&minus;25.4% vs. base <code>uffd</code>), and complete the 512-VM run 2.42&times; faster (142.6&nbsp;s vs. 345.5&nbsp;s).</p>
  <p>In co-located 10&nbsp;GiB traces (<code>T3-100</code>: 100 sparse Firecracker VMs = 66.25&nbsp;GiB nominal alongside a calibrated NVMe KV workload), zero-swap <code>uffd</code> (5&nbsp;GiB KV / 5&nbsp;GiB SB) outperforms Linux swap (3&nbsp;GiB KV / 7&nbsp;GiB SB, 8.2&nbsp;GiB swap) on makespan (178.4 vs. 184.8&nbsp;s, &minus;3.5%), TTFT p95 (815.6 vs. 2,403&nbsp;ms, 2.95&times; faster), turn p95 (8.09 vs. 13.29&nbsp;s, &minus;39.1%), and sandbox NVMe reads (10.8 vs. 210.3&nbsp;GiB, &minus;94.9%). On a bursty 24-VM trace (<code>T5</code>), enabling <code>NVMeIOGate</code> lowers TTFT p95 by a further 55.7% (1,947 &rarr; 862&nbsp;ms across 219 yields).</p>

  <div class="span-all">
    <div class="fig-box">
      {fig2}
      <div class="caption"><b>Figure 2:</b> Firecracker density inside a strict 5.0&nbsp;GiB cgroup&nbsp;v2 cap. (a)&nbsp;Linux swap OOMs at <i>N</i>&nbsp;=&nbsp;321 (8&nbsp;GiB) and <i>N</i>&nbsp;=&nbsp;905 (32&nbsp;GiB), whereas Coloco packs all 1,024/1,024 VMs cleanly. (b)&nbsp;Non-swappable kernel metadata climbs linearly to 2.81&nbsp;GiB under swap but stays flat at 0.25&nbsp;GiB (11.2&times; lower) when idle VMs exit on freeze.</div>
    </div>
  </div>

  <h3>5.2 Q2: Live <code>vLLM 0.35.0</code> Policy Adaptation and Cliff Guard</h3>
  <p>We first verified <code>cache_salt</code> isolation live on both models: distinct salts always incurred full cold prefill (1,674 &rarr; 105 &rarr; 1,595&nbsp;ms on 7B; 3,991 &rarr; 180 &rarr; 3,876&nbsp;ms on 14B-AWQ). Figure&nbsp;3(b) plots the Stage&nbsp;0b staging-buffer cliff on 14B-AWQ (0.79&times;&ndash;0.87&times; thrashing at 2.0&nbsp;GiB vs. 2.60&times;&ndash;2.85&times; speedup at 6.0&nbsp;GiB), which <code>coloc-sandbox gen-vllm-config</code> now rejects statically at configuration time.</p>

  <div class="tbl-wrap">
    <div class="tbl-cap"><b>Table 2:</b> Live <code>vLLM 0.35.0</code> 96-turn real-code sweep (<code>T4</code>) on NVIDIA L4 (7B &amp; 14B-AWQ).</div>
    <table>
      <thead>
        <tr><th>Policy</th><th>Makespan</th><th>TTFT p50</th><th>Short p95</th><th>Heavy p95</th><th>NVMe Rd</th></tr>
      </thead>
      <tbody>
        <tr class="subhdr"><td colspan="6">Qwen2.5-Coder-14B-Instruct-AWQ (8.0 GiB CPU KV)</td></tr>
        <tr><td>Stock LRU+FCFS</td><td>512.3 s</td><td>28,496 ms</td><td>72,129 ms</td><td>229,543 ms</td><td>201.3G</td></tr>
        <tr><td>vLLM ARC+Pri</td><td>439.0 s</td><td>8,388 ms</td><td>55,593 ms</td><td>155,771 ms</td><td>158.9G</td></tr>
        <tr><td>Static High-Q+Pri</td><td>487.8 s</td><td>7,681 ms</td><td>34,731 ms</td><td>172,026 ms</td><td>208.4G</td></tr>
        <tr><td>Static Low-Q+Pri</td><td>423.1 s</td><td>10,602 ms</td><td>52,420 ms</td><td><b>124,649 ms</b></td><td>153.6G</td></tr>
        <tr class="hl"><td>Coloco <code>auto_belady</code></td><td>413.2 s</td><td>6,954 ms</td><td>34,618 ms</td><td>130,824 ms</td><td>145.5G</td></tr>
        <tr class="subhdr"><td colspan="6">Qwen2.5-Coder-7B-Instruct (3.0 GiB CPU KV)</td></tr>
        <tr><td>Stock LRU+FCFS</td><td>129.0 s</td><td>3,007 ms</td><td>9,552 ms</td><td>30,489 ms</td><td>27.4G</td></tr>
        <tr><td>vLLM ARC+FCFS</td><td>117.0 s</td><td>2,912 ms</td><td>7,159 ms</td><td>9,681 ms</td><td><b>14.1G</b></td></tr>
        <tr><td>Static High-Q+FCFS</td><td><b>114.7 s</b></td><td>2,402 ms</td><td>9,339 ms</td><td>10,998 ms</td><td>15.3G</td></tr>
        <tr><td>Static Low-Q+FCFS</td><td>117.0 s</td><td>2,791 ms</td><td>8,447 ms</td><td>10,127 ms</td><td>20.5G</td></tr>
        <tr class="hl"><td>Coloco <code>auto_belady</code></td><td>119.6 s</td><td>1,906 ms</td><td>3,015 ms</td><td>9,661 ms</td><td>21.3G</td></tr>
      </tbody>
    </table>
  </div>

  <p>Table&nbsp;2 and Figure&nbsp;3(a) compare stock LRU, ARC&nbsp;[8], fixed <code>high_q</code> and <code>low_q</code> phase orders, and Coloco&rsquo;s self-adapting <code>auto_belady</code> on a 96-turn real-code workload (<code>T4</code>). Static phase ordering is fragile: <code>high_q</code> achieves the shortest makespan on 7B (114.7&nbsp;s, &minus;44.2% NVMe reads) but regresses on 14B-AWQ (487.8&nbsp;s, +3.5% NVMe reads over LRU). By contrast, <code>auto_belady</code> adapts automatically to queue depth: on 14B-AWQ it outperforms every baseline simultaneously (413.2&nbsp;s makespan, &minus;19.3%; 6,954&nbsp;ms TTFT p50, 4.10&times; faster; 34.6&nbsp;s short-turn p95, 2.08&times; faster; and 145.5&nbsp;GiB NVMe reads, &minus;27.8%) with zero unknown-phase evictions across 4,054 evictions. On 7B, it delivers the lowest median TTFT (1,906&nbsp;ms, &minus;36.6%), 3.17&times; faster short-turn p95, and &minus;68.3% lower heavy-turn p95.</p>

  <div class="span-all">
    <div class="fig-box">
      {fig3}
      <div class="caption"><b>Figure 3:</b> Live <code>vLLM 0.35.0</code> GPU results on <code>Qwen2.5-Coder-14B-AWQ</code>. (a)&nbsp;<code>auto_belady</code> + aged priority outperforms LRU, ARC, and both static phase policies simultaneously on makespan (&minus;19.3%), TTFT p50 (4.10&times;), and NVMe reads (&minus;27.8%). (b)&nbsp;Reproduced Stage&nbsp;0b staging-buffer cliff (2.0&nbsp;GiB vs. 6.0&nbsp;GiB CPU KV buffer).</div>
    </div>
  </div>

  <h3>5.3 Q3: Co-Located Coding-Agent Scaling on One GPU</h3>
  <p>Figure&nbsp;4(a) measures 2-turn co-located coding agents inside a strict 3.0&nbsp;GiB sandbox RAM cap alongside live <code>vLLM</code> (3.0&nbsp;GiB CPU KV). Unscheduled agents hit 3 OOM kills at <i>N</i>&nbsp;=&nbsp;24 (3.28&nbsp;GiB nominal). With zero-swap freezing, the same 3.0&nbsp;GiB cap sustains 0 OOM kills through <i>N</i>&nbsp;=&nbsp;128 (17.5&nbsp;GiB nominal, 8&times; higher safe capacity), keeping the L4 GPU at 98.5%&ndash;99.0% average utilization (71.3&nbsp;W of 72&nbsp;W TDP) and peaking at 45.0&nbsp;tok/s at <i>N</i>&nbsp;=&nbsp;64. At <i>N</i>&nbsp;=&nbsp;192, our initial soft-admission timeout allowed waiting threads to spill into <code>memory.max</code> during <code>pytest</code> forks, causing 4 OOM kills and motivating the hard admission invariant in Eq.&nbsp;(1).</p>
  <p>Figure&nbsp;4(b) ablates Coloco&rsquo;s full 4-turn stack (hard admission, incremental delta checkpoints, <code>PhaseMapSHM</code>, and <code>NVMeIOGate</code>) against the full-dump soft-admission baseline under uncapped concurrency. At <i>N</i>&nbsp;=&nbsp;64 (256 turns), Coloco reduces makespan by 28.4% (153.7 &rarr; 110.1&nbsp;s) and lifts decode throughput by 36.0% (51.4 &rarr; 69.9&nbsp;tok/s, 68.4% total KV hit rate). At <i>N</i>&nbsp;=&nbsp;128 (512 turns, 17.5&nbsp;GiB nominal), Coloco cuts makespan by 28.8% (316.1 &rarr; 225.1&nbsp;s), increases throughput by 40.4% (49.3 &rarr; 69.2&nbsp;tok/s, 99.0% GPU utilization), halves NVMe writes (70.4 &rarr; 30.5&nbsp;GiB, &minus;56.6%), holds mid-run peak kernel RAM to 12.7&nbsp;MiB, and completes 128/128 agents with zero OOM kills (0.74% unknown evictions). At <i>N</i>&nbsp;=&nbsp;128, the workload reaches the single-L4 GPU queueing limit (TTFT p95 = 117.1&nbsp;s), confirming that RAM OOMs are no longer the bottleneck.</p>

  <div class="span-all">
    <div class="fig-box">
      {fig4}
      <div class="caption"><b>Figure 4:</b> Co-located real OSS coding agents (<code>click</code>, <code>flask</code>, <code>httpx</code>, <code>requests</code> + <code>pytest</code> + live <code>vLLM</code>) inside a strict 3.0&nbsp;GiB sandbox cap. (a)&nbsp;2-turn ramp: unscheduled agents OOM-crash at <i>N</i>&nbsp;=&nbsp;24, while zero-swap freezing scales 8&times; further (<i>N</i>&nbsp;=&nbsp;128, 0 OOM, 98.5% GPU) before soft admission leaks 4 OOM kills at <i>N</i>&nbsp;=&nbsp;192. (b)&nbsp;4-turn uncapped ablation: Coloco&rsquo;s hard admission, delta checkpoints, <code>PhaseMapSHM</code>, and <code>NVMeIOGate</code> raise throughput by +40.4% and cut makespan by 28.8% at <i>N</i>&nbsp;=&nbsp;128 with zero OOMs.</div>
    </div>
  </div>

  <h3>5.4 Q4: Pure Scheduler Impact on Mixed Fleets</h3>
  <p>Uniform benchmarks understate scheduling difficulty because every agent shares similar turn counts and context lengths. To isolate pure scheduler impact under realistic mixed load, we construct a randomized fleet (<code>seed=42</code>) combining ~45% Simple (2&ndash;3 turns, 1.5k&rarr;3.5k tok), ~35% Medium (4&ndash;6 turns, 4k&rarr;10k tok), ~15% Complex (8&ndash;12 turns, expanding 10k&rarr;22k tok, 200&ndash;270&nbsp;MiB RSS), and ~5% Sleeper (3&ndash;5 turns, 15&ndash;26&nbsp;s idle pauses), with strict per-agent <code>cache_salt</code>. Crucially, our control baseline (<code>LRU+FCFS</code>) uses the <i>exact same</i> zero-swap delta-checkpoint runtime and <code>destroy_agent()</code> teardown as Coloco, so any difference between the two rows is purely due to scheduling (<code>auto_belady</code> + <code>PhaseMapSHM</code> + VFT priority + <code>NVMeIOGate</code>).</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 3:</b> Randomized heterogeneous coding fleet (<code>seed=42</code>, per-agent salt, 3.0&nbsp;GiB SB + 3.0&nbsp;GiB CPU KV, uncapped). <code>LRU+FCFS</code> (control) and Coloco run identical zero-swap delta sandbox runtimes.</div>
      <table>
        <thead>
          <tr>
            <th>Scheduler</th><th><i>N</i> (Turns)</th><th>Verified / OOM / Err</th><th>Makespan</th><th>tok/s</th>
            <th>TTFT p50 / p95</th><th>Simple / Cplx Done</th><th>Cplx Warm p50</th>
            <th>Total KV Hit % (Reused)</th><th>NVMe Rd</th><th>IO Yields</th><th>Peak RAM / Kern</th>
          </tr>
        </thead>
        <tbody>
          <tr class="warn">
            <td>Unscheduled</td><td>48 (100/216)</td><td><b>28/48 / 20 / 20</b></td><td>160.6 s*</td><td>53.8</td>
            <td>18.3 / 68.3 s</td><td>97.2 s / <i>0 ok</i></td><td><i>crash</i></td>
            <td>44.6% (0.20M)</td><td>5.4G</td><td>0</td><td><b>3,072</b> / 11.6M</td>
          </tr>
          <tr>
            <td>LRU+FCFS (ctrl)</td><td>48 (216/216)</td><td>48/48 / 0 / 0</td><td>568.6 s</td><td>36.5</td>
            <td>21.6 / 73.7 s</td><td>118.6 / 487.7 s</td><td>11.5 s (2.88&times;)</td>
            <td>56.5% (1.12M)</td><td>180.6G</td><td>0</td><td>2,316 / 9.8M</td>
          </tr>
          <tr class="hl">
            <td>Coloco (VFT)</td><td>48 (216/216)</td><td>48/48 / 0 / 0</td><td>493.4 s (&minus;13.2%)</td><td>44.3 (+21.4%)</td>
            <td>14.6 / 57.0 s</td><td>79.3 / 430.6 s</td><td>9.19 s (7.30&times;)</td>
            <td>70.1% (1.38M)</td><td>129.5G</td><td>497</td><td>2,302 / 9.4M</td>
          </tr>
          <tr>
            <td>LRU+FCFS (ctrl)</td><td>96 (425/425)</td><td>96/96 / 0 / 0</td><td><b>1,293.7 s</b></td><td>29.8</td>
            <td>97.8 / 158.0 s</td><td>267.0 / 1,151.7 s</td><td>81.4 s (1.05&times;)</td>
            <td>25.8% (0.98M)</td><td>523.9G</td><td>0</td><td>2,609 / 13.4M</td>
          </tr>
          <tr class="warn">
            <td>Coloco (static SRPF)</td><td>96 (334/425)</td><td><b>84/96 / 0 / 12</b></td><td><i>540.4 s&dagger;</i></td><td><i>53.3&dagger;</i></td>
            <td><i>6.14 / 104.4 s</i></td><td><i>49.1 / 488.8 s</i></td><td><i>3.72 s</i></td>
            <td><i>66.0% (1.57M)</i></td><td><i>175.3G</i></td><td>469</td><td>2,374 / 9.8M</td>
          </tr>
          <tr class="hl">
            <td>Coloco (VFT)</td><td>96 (425/425)</td><td>96/96 / 0 / 0</td><td>1,312.3 s (+1.4%)</td><td>30.5 (+2.3%)</td>
            <td>86.0 / 148.7 s</td><td>198.0 / 1,153.0 s</td><td>75.2 s (1.53&times;)</td>
            <td>28.7% (1.09M)</td><td>500.9G</td><td>2,188</td><td>2,574 / 12.6M</td>
          </tr>
        </tbody>
      </table>
      <div class="tbl-note">* Unscheduled crashed mid-run (20 OOM kills, 0/7 Complex survived). &dagger; Static SRPF ablation starved 12/13 Complex Turn-0 requests past the 300&nbsp;s HTTP timeout.</div>
    </div>
  </div>

  <p>Table&nbsp;3 and Figure&nbsp;5 summarize the results. At <i>N</i>&nbsp;=&nbsp;48 (6.1&nbsp;GiB nominal sandbox RAM), unscheduled execution collapses with 20 OOM kills and 0/7 surviving Complex agents. Both delta-runtime configurations complete 48/48 agents with zero OOMs. Holding the runtime identical, Coloco (VFT) improves every tier simultaneously: makespan drops 13.2% (568.6 &rarr; 493.4&nbsp;s), decode throughput increases 21.4% (36.5 &rarr; 44.3&nbsp;tok/s), median TTFT drops 32.3% (21.6 &rarr; 14.6&nbsp;s), Simple completion drops 33.1% (118.6 &rarr; 79.3&nbsp;s), and Complex completion also drops 11.7% (487.7 &rarr; 430.6&nbsp;s). Ground-truth <code>vLLM /metrics</code> confirm that total KV hit rate rises by 13.6 percentage points (56.5% &rarr; 70.1%, 1.38M vs. 1.12M reused tokens), cutting NVMe reads by 28.3% (180.6 &rarr; 129.5&nbsp;GiB).</p>
  <p>At <i>N</i>&nbsp;=&nbsp;96 (12.08&nbsp;GiB nominal sandbox RAM, 425 turns), the ablation between static SRPF and VFT directly validates Proposition&nbsp;1. Static SRPF starved 12/13 Complex agents past the 300&nbsp;s timeout (84/96 verified). Replacing static SRPF with VFT completed all 96/96 agents (425/425 turns, zero timeouts, zero OOMs) while still improving Simple completion by 25.8% (267.0 &rarr; 198.0&nbsp;s), TTFT p50/p95 by 12.1% and 5.9%, all three tier p95 latencies, GPU KV hit rate by 3.8&times; (0.5% &rarr; 1.9%), and NVMe reads by 23.0&nbsp;GiB. Across the messy sweep, <code>VLLMPhaseAwareCachePolicy</code> logged 59,876 evictions over 2,170 lock-free SHM reloads, evicting 1,170 <code>CLOSED</code> and 4,300 <code>IDLE</code> blocks while protecting 99.75% of <code>ACTING</code> blocks (148 evicted) and keeping unknown evictions to 0.63% (379).</p>

  <div class="span-all">
    <div class="fig-box">
      {fig5}
      <div class="caption"><b>Figure 5:</b> Pure scheduler comparison on the randomized heterogeneous coding fleet (<code>seed=42</code>, identical delta runtime). (a)&nbsp;At <i>N</i>&nbsp;=&nbsp;48, Coloco (VFT) improves every tier and metric simultaneously. (b)&nbsp;At <i>N</i>&nbsp;=&nbsp;96, VFT eliminates Turn-0 starvation (96/96 verified) while exposing the physical capacity limit of <code>vLLM</code>&rsquo;s static 3.0&nbsp;GiB CPU KV buffer.</div>
    </div>
  </div>

  <h2>6. Where Coloco Stops Working: Static KV Pinning and Next Steps</h2>
  <p>The contrast between <i>N</i>&nbsp;=&nbsp;48 and <i>N</i>&nbsp;=&nbsp;96 in Figure&nbsp;5(b) reveals an important boundary. At <i>N</i>&nbsp;=&nbsp;48, the active KV working set fits across GPU VRAM plus the 3.0&nbsp;GiB CPU KV buffer, allowing phase-aware eviction to lift KV hits to 70.1% and cut makespan by 13.2%. At <i>N</i>&nbsp;=&nbsp;96, thirteen 22k-token Complex agents plus 83 other sessions generate roughly 15&nbsp;GiB of concurrent live KV state inside the same static 3.0&nbsp;GiB CPU buffer. Even with phase-aware eviction, KV hit rate drops to 28.7% (vs. 25.8% for LRU) and makespan flattens (1,312 vs. 1,294&nbsp;s).</p>
  <p>The underlying constraint sits inside stock <code>vLLM 0.35.0</code>: <code>TieringOffloadingSpec</code> allocates a single monolithic <code>pin_memory=True</code> CPU buffer at server startup and cannot grow or shrink at runtime. During deep-queue stretches at <i>N</i>&nbsp;=&nbsp;96, most sandboxes sit frozen in &lt;&nbsp;13&nbsp;MiB of kernel RAM, leaving unused headroom inside the separate 3.0&nbsp;GiB sandbox cgroup that <code>vLLM</code> cannot borrow. Conversely, during transient build bursts, idle CPU KV RAM cannot be returned to sandboxes.</p>
  <p>Our telemetry module (<code>coloc_sandbox/rebalancer.py</code>) already monitors live <code>vLLM /metrics</code> alongside cgroup&nbsp;v2 PSI. Removing this static partition in the next iteration requires replacing <code>vLLM</code>&rsquo;s monolithic CPU KV tensor with an <i>elastic slab allocator</i> of 128&ndash;256&nbsp;MiB independently registered host slabs: when offload hit rate drops while sandbox PSI is zero, the coordinator freezes idle sandboxes, lowers <code>memory.max</code> by one slab, and signals <code>vLLM</code> to register a new CPU KV slab; when sandbox admission demand spikes, <code>vLLM</code> drains and unpins one slab via <code>auto_belady</code> (<code>CLOSED</code> &rarr; <code>IDLE</code> first) and returns that memory to <code>memory.max</code>.</p>
  <p>Two experimental limitations also merit note. First, because GCP L4 VMs do not expose nested <code>/dev/kvm</code>, Firecracker density (&sect;5.1) and live GPU co-location (&sect;5.3&ndash;5.4) ran on separate instances, with OS-process delta sandboxes standing in for Firecracker VMs on the L4 host; bare-metal Linux machines with both <code>/dev/kvm</code> and a GPU run both layers together. Second, a single L4 GPU (24&nbsp;GB VRAM) saturates on decode compute around <i>N</i>&nbsp;=&nbsp;48&ndash;128 active coding agents; higher-bandwidth unified-memory machines shift the GPU queue knee upward while preserving the same RAM and NVMe sharing trade-offs.</p>

  <h2>7. Related Work</h2>
  <p>Firecracker&nbsp;[1] and REAP&nbsp;[2] established lightweight microVM snapshotting and working-set prefetching for stateless serverless functions, where invocations are brief and host memory is not shared with a local LLM. Coloco builds on golden snapshots and <code>userfaultfd</code> paging, adding dirty-page delta freezing and full process exit so non-swappable kernel metadata cannot exhaust a strict zero-swap RAM cap across hundreds of stateful agents.</p>
  <p>On the LLM serving side, vLLM&nbsp;[3], SGLang&nbsp;[4], CachedAttention&nbsp;[5], and CacheGen&nbsp;[6] improve GPU KV allocation, prefix trees, compression, and multi-tier offloading, while ARC&nbsp;[8] balances recency and frequency without application hints. Coloco sits orthogonally at the OS&ndash;engine boundary: it feeds authoritative sandbox lifecycle state (<code>PhaseMapSHM</code>, <code>SANDBOX DESTROY</code>) into <code>vLLM</code>&rsquo;s eviction policy, prevents Turn-0 priority starvation using fair-queueing virtual finish times&nbsp;[9], and mediates shared NVMe contention via <code>NVMeIOGate</code>.</p>

  <h2>8. Conclusion</h2>
  <p>Running large fleets of stateful coding agents alongside a local LLM on one machine exposes failure modes that neither OS swap nor phase-blind LLM caches handle alone. Coloco (<code>v0.0.1</code>) shows that exiting idle microVMs on dirty-page freeze removes the swap kernel-metadata OOM wall (1,024 calibrated C VMs and 512 real Python&nbsp;3.14 VMs in 5.0&nbsp;GiB RAM with zero OOMs and zero swap), self-adapting <code>auto_belady</code> eviction reduces makespan (&minus;19.3%) and median TTFT (4.10&times;) on 14B-AWQ, Virtual Finish Time deadlines eliminate Turn-0 priority starvation on mixed fleets (96/96 verified, zero timeouts), and joint phase-aware scheduling yields +21.4% throughput, +13.6&nbsp;pts KV hit rate, and &minus;28.3% NVMe reads over an identical-runtime LRU+FCFS baseline at <i>N</i>&nbsp;=&nbsp;48. At higher concurrency (<i>N</i>&nbsp;=&nbsp;96), stock <code>vLLM</code>&rsquo;s static startup-pinned CPU KV buffer becomes the limiting factor, pointing directly to elastic slab-based RAM sharing between KV cache and sandboxes as our next step.</p>

  <h2>References</h2>
  <ol class="refs">
    <li>A. Agache et al., &ldquo;Firecracker: Lightweight Virtualization for Serverless Applications,&rdquo; <i>USENIX NSDI</i>, 2020, pp. 419&ndash;434.</li>
    <li>D. Ustiugov et al., &ldquo;Benchmarking, Analysis, and Optimization of Serverless Function Snapshots,&rdquo; <i>ACM ASPLOS</i>, 2021, pp. 559&ndash;572.</li>
    <li>W. Kwon et al., &ldquo;Efficient Memory Management for Large Language Model Serving with PagedAttention,&rdquo; <i>ACM SOSP</i>, 2023, pp. 611&ndash;626.</li>
    <li>L. Zheng et al., &ldquo;SGLang: Efficient Execution of Structured Language Model Programs,&rdquo; <i>NeurIPS</i>, 2024.</li>
    <li>B. Gao et al., &ldquo;Cost-Efficient Large Language Model Serving for Multi-Turn Conversations with CachedAttention,&rdquo; <i>USENIX ATC</i>, 2024.</li>
    <li>Y. Liu et al., &ldquo;CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving,&rdquo; <i>ACM SIGCOMM</i>, 2024.</li>
    <li>L. A. B&eacute;l&aacute;dy, &ldquo;A Study of Replacement Algorithms for a Virtual-Storage Computer,&rdquo; <i>IBM Systems Journal</i>, 5(2):78&ndash;101, 1966.</li>
    <li>N. Megiddo and D. S. Modha, &ldquo;ARC: A Self-Tuning, Low Overhead Replacement Cache,&rdquo; <i>USENIX FAST</i>, 2003, pp. 115&ndash;130.</li>
    <li>A. Demers, S. Keshav, and S. Shenker, &ldquo;Analysis and Simulation of a Fair Queueing Algorithm,&rdquo; <i>ACM SIGCOMM</i>, 1989, pp. 1&ndash;12.</li>
    <li>A. K. Parekh and R. G. Gallager, &ldquo;A Generalized Processor Sharing Approach to Flow Control,&rdquo; <i>IEEE/ACM Trans. Networking</i>, 1(3), 1993.</li>
    <li>B. Hui et al., &ldquo;Qwen2.5-Coder Technical Report,&rdquo; <i>arXiv:2409.12186</i>, 2024.</li>
    <li>T. Heo and J. Weiner, &ldquo;Control Group v2 and Pressure Stall Information (PSI),&rdquo; <i>Linux Kernel Documentation</i>, 2024.</li>
    <li>A. Arcangeli et al., &ldquo;Userfaultfd: User-Space Page Fault Handling,&rdquo; <i>Linux Kernel Documentation</i>, 2024.</li>
  </ol>

</div>
</body>
</html>"""


def main() -> int:
    chrome = _find_chrome()
    print(f"Using headless browser: {chrome}")
    convert_svg_figures_to_pdf(chrome)
    html = build_paper_html()
    out_pdf = PAPER_DIR / "main.pdf"
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "paper.html"
        hp.write_text(html, encoding="utf-8")
        _chrome_print(chrome, hp, out_pdf)
    print(f"Built {out_pdf} ({out_pdf.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
