#!/usr/bin/env python3
"""Compile vector PDF figures (for pdflatex/Overleaf/arXiv) and two-column paper2/main.pdf.

Uses local Google Chrome headless printing to produce crisp vector PDFs with zero
LaTeX installation required, while keeping paper2/main.tex + paper2/figures/*.pdf
100% synchronized and ready for Overleaf or TeX Live compilation.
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
    raise SystemExit("Google Chrome / Chromium not found; compile paper2/main.tex via pdflatex.")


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
        w, h = (int(m.group(1)), int(m.group(2))) if m else (920, 355)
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
    fig2 = _embed_svg("fig2_e1_matched_and_inversion.svg")
    fig3 = _embed_svg("fig3_e2_ablation_ladder.svg")
    fig4 = _embed_svg("fig4_e3_bidirectional_trace.svg")
    fig5 = _embed_svg("fig5_e4_32b_and_vlm.svg")
    fig6 = _embed_svg("fig6_e5_poisson_and_n512.svg")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets</title>
<style>
  @page {{
    size: letter;
    margin: 0.46in 0.50in 0.48in 0.50in;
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
    font-size: 8.55pt;
    line-height: 1.24;
    color: #111827;
    margin: 0;
    padding: 0;
    text-align: justify;
    hyphens: auto;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 10pt;
    padding-bottom: 6pt;
    border-bottom: 0.75pt solid #CBD5E1;
  }}
  .title-block h1 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 13.4pt;
    font-weight: 700;
    line-height: 1.24;
    color: #0F172A;
    margin: 0 0 5pt 0;
  }}
  .author {{
    font-size: 10.2pt;
    font-weight: 600;
    color: #1E293B;
    margin: 0;
  }}
  .affil {{
    font-size: 8.6pt;
    color: #475569;
    margin: 2.5pt 0 0 0;
  }}
  .columns {{
    column-count: 2;
    column-gap: 0.25in;
  }}
  .abstract {{
    margin: 0 0 8pt 0;
    padding: 0 0 6pt 0;
    border-bottom: 0.6pt solid #E2E8F0;
    font-size: 8.35pt;
    line-height: 1.25;
  }}
  .abstract-title {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 8.6pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    color: #0F172A;
    margin-bottom: 3.5pt;
  }}
  h2 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 9.8pt;
    font-weight: 700;
    color: #0F172A;
    margin: 8.5pt 0 3.5pt 0;
    break-after: avoid;
  }}
  h3 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 8.8pt;
    font-weight: 700;
    color: #1E293B;
    margin: 6.5pt 0 2.2pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 4.6pt 0;
  }}
  ul, ol {{
    margin: 1.5pt 0 4.8pt 0;
    padding-left: 13.5pt;
  }}
  li {{
    margin-bottom: 2.0pt;
  }}
  code {{
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 7.55pt;
    color: #0F172A;
  }}
  .eq-block {{
    margin: 5pt 0;
    padding: 3.5pt 5pt;
    font-family: "Times New Roman", Times, serif;
    font-size: 8.4pt;
    text-align: center;
    break-inside: avoid;
  }}
  .eq-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 5pt;
  }}
  .eq-body {{ flex: 1; text-align: center; }}
  .eq-num {{ font-size: 8.1pt; color: #334155; }}
  .span-all {{
    column-span: all;
    margin: 5pt 0 6pt 0;
    break-inside: avoid;
  }}
  .fig-box svg {{
    width: 94% !important;
    margin: 0 auto;
  }}
  .caption {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 7.7pt;
    line-height: 1.26;
    color: #334155;
    margin-top: 3.5pt;
    text-align: left;
  }}
  .caption b {{ color: #0F172A; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 6.25pt;
    margin: 2.5pt 0 4pt 0;
    break-inside: avoid;
  }}
  .tbl-wrap {{
    margin: 5pt 0 6.5pt 0;
    break-inside: avoid;
  }}
  .tbl-cap {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 7.65pt;
    color: #1E293B;
    margin-bottom: 2.5pt;
    text-align: left;
  }}
  th {{
    text-align: right;
    padding: 2.2pt 2.1pt;
    border-top: 1.2pt solid #0F172A;
    border-bottom: 0.75pt solid #475569;
    font-weight: 700;
    color: #0F172A;
    white-space: nowrap;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  td {{
    text-align: right;
    padding: 1.9pt 2.1pt;
    border-bottom: 0.35pt solid #E2E8F0;
    color: #1E293B;
    white-space: nowrap;
  }}
  tr.hl td {{
    background: #F0FDF4;
    font-weight: 700;
    color: #0F172A;
  }}
  tr.warn td {{
    background: #FEF2F2;
  }}
  tr.sep td {{
    border-top: 0.8pt solid #94A3B8;
  }}
  table tbody tr:last-child td {{
    border-bottom: 1.2pt solid #0F172A;
  }}
  .tbl-note {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 6.45pt;
    line-height: 1.24;
    color: #475569;
    margin-top: 2pt;
    text-align: left;
  }}
  .lesson-box {{
    margin: 0 0 4.8pt 0;
  }}
  .refs {{
    font-size: 7.1pt;
    line-height: 1.19;
    padding-left: 14pt;
    margin-top: 2pt;
  }}
  .refs li {{
    margin-bottom: 1.4pt;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1>Elastic Unified-Memory Co-Packing: Bidirectional KV&ndash;Sandbox Slab Swapping<br>and Lifecycle-Aware Admission for Local AI Agent Fleets</h1>
  <p class="author">Avinash Patnala</p>
  <p class="affil">Independent Researcher &nbsp;&middot;&nbsp; CoPack-Agents (<code>v0.0.2</code>) Technical Report</p>
</div>

<div class="columns">

  <div class="abstract">
    <div class="abstract-title">Abstract</div>
    Single-node unified-memory workstations such as NVIDIA DGX Spark (121&nbsp;GiB) eliminate discrete PCIe transfer walls between CPU and GPU, making it practical to co-locate a local open-weights LLM alongside hundreds of stateful AI agent sandboxes. Yet stock inference engines still carve host DRAM into a rigid, startup-pinned KV cache pool disconnected from co-located sandboxes. In our prior work (<code>CoPack-Agents v0.0.1</code> [1]), this static boundary caused KV hit rates to collapse from 70.1% to 28.7% at <i>N</i>&nbsp;=&nbsp;96 agents even while sandbox RAM sat under-utilized.<br><br>
    We present <code>CoPack</code> (<code>CoPack-Agents v0.0.2</code>), an elastic memory and admission-control system for single-node Linux unified-memory hosts (TP=1). Four integrated mechanisms close the static-KV gap without kernel patches or core <code>vLLM</code> forks: (1) an OS <code>mmap</code>/<code>munmap</code> elastic Tier-2 KV slab pool (<code>ElasticRAMSlabTierManager</code>) coupled with a two-phase shrink-before-grow conservation protocol (<code>BudgetSHM</code>&nbsp;v2) that shifts physical memory bidirectionally between KV slabs and zero-swap sandbox <code>cgroup v2</code> ceilings; (2) proactive <code>PHASE_CLOSED</code> KV reaping, lock-free dual-pinned slab compaction, and write-on-evict <code>ExclusiveDiskSpillStore</code> replacing inclusive write-through SSD mirroring; (3) tier-specialized eviction (<code>low_queue</code> on the Tier-1 DMA staging gateway, <code>auto_belady</code> on Tier-2 retention slabs); and (4) an OpenAI-compatible admission proxy (<code>copackd</code>) implementing a two-level QoS <code>QueuePacingGate</code> with smooth WFQ wait-credit aging, multimodal token estimation, and idle-TTL reaping.<br><br>
    We evaluate <code>CoPack</code> on a live NVIDIA DGX Spark (GB10, 121&nbsp;GiB unified RAM, zero swap) running <code>vLLM 0.35.0</code> across five matched-memory workloads (E1&ndash;E5) spanning <code>Qwen2.5-Coder-7B</code> (FP8), <code>Qwen2.5-32B-FP8</code> (64 layers, 32&nbsp;MiB blocks), and multimodal <code>Qwen2.5-VL-7B</code>. Across all 11 recorded traces, physical memory conservation holds with 0 violations and 0 OOM kills. In our cleanest zero-spill steady-state test (E5a, open-loop Poisson <i>N</i>&nbsp;=&nbsp;256 at 0.5&nbsp;agents/s), <code>CoPack</code> achieves 0 evictions, 0 disk spills, &minus;94.5% physical NVMe writes (51.1&nbsp;&rarr;&nbsp;2.83&nbsp;GiB), &minus;76.8% NVMe reads, 2.3&times; lower <code>HIGH</code> p95, and &minus;25.1% <code>NORMAL</code> p95 while trading +2.6% makespan, +14.7% overall User TTFT p95, and 4.7&times; slower <code>BATCH</code> p95. Across single-wave bursts (E1, E3, E4a, E5b), <code>CoPack</code> cuts logical KV disk reads by 83.3%&ndash;90.8% (and physical <code>dm-2</code> NVMe reads by 82.7%&ndash;99.3%, where buffered spill files on E1/E3/E4a partially benefited from Linux host page cache&mdash;a confounder we quantify explicitly and address via <code>POSIX_FADV_DONTNEED</code>), breathes bidirectionally across 3.0&nbsp;&harr;&nbsp;17.0&nbsp;GiB in 4.2&nbsp;s (E3), and cuts <code>HIGH</code> QoS p50 by 12.0&times;&ndash;53.5&times;. At the same time, we report every honest regression and methodological caveat: Tier-1&harr;Tier-2 DRAM copying adds +6.5% (E1) to +11.3% (E4a) makespan and regresses overall User TTFT p95 (+2.2% to +16.6%) vs. stock <code>vLLM</code>, E5b increases physical NVMe writes +18.5% while completing all 2,352 turns, and admission-gate wait sat outside the 600&nbsp;s HTTP socket timeout. Finally, we distill five generalizable systems lessons from nine hours of live unified-memory stress testing&mdash;spanning <i>Two-Tier Policy Inversion</i>, engine-internal DRAM copy taxes, <code>cgroup v2</code> ghost page cache, resource-domain signal decoupling, and fairness&ndash;endurance Pareto control.
  </div>

  <h2>1. Introduction</h2>
  <p>Local deployment of multi-agent AI fleets&mdash;combining coding workers, browser/GUI automation agents, document-analysis RAG sessions, stateless monitors, and latency-sensitive alerts&mdash;is moving onto high-memory unified-memory workstations such as NVIDIA DGX Spark (121&nbsp;GiB). On these single-node systems (TP=1), CPU and GPU share one physical DRAM pool, enabling a single operator to run an open-weights 7B&ndash;32B or multimodal model alongside dozens or hundreds of isolated agent sandboxes on one host.</p>
  <p>In our prior work (<code>CoPack-Agents v0.0.1</code> [1]), we eliminated swap-induced kernel metadata exhaustion via zero-swap dirty-page freezing and introduced phase-aware KV eviction (<code>auto_belady</code>) plus Virtual Finish Time (VFT) scheduling inside <code>vLLM 0.35.0</code> [2]. However, that evaluation exposed an architectural wall: stock <code>vLLM</code> pins a static CPU KV buffer (<code>cpu_bytes_to_use</code>) at startup. Once a fleet&rsquo;s live KV working set outgrew that static ceiling at <i>N</i>&nbsp;=&nbsp;96 agents, KV hit rates collapsed from 70.1% to 28.7%, even while gigabytes of host DRAM sat idle inside the sandbox cgroup&mdash;and conversely, static KV-heavy partitions starved concurrent sandbox bursts.</p>
  <p>Removing that static boundary on live unified-memory hardware requires solving four coupled systems challenges:</p>
  <ol>
    <li><b>Physical reclamation vs. logical accounting:</b> Standard user-space allocators rarely return freed arenas to Linux. Shifting physical RAM from KV cache to a zero-swap sandbox cgroup without OOM kills requires slab-granular <code>mmap</code>/<code>munmap</code> reclamation verified by a shrink-before-grow handshake and clean-page-cache-aware working-set telemetry.</li>
    <li><b>Multi-tier eviction pathology:</b> Stacking a phase-aware eviction policy (<code>auto_belady</code>) identically across a small Tier-1 DMA staging gateway and a larger Tier-2 DRAM slab pool triggers destructive <code>PHASE_THINKING</code> re-promotion thrashing, doubling makespan unless eviction roles are specialized by tier.</li>
    <li><b>Inclusive write amplification and dead KV zombies:</b> Stock <code>vLLM</code>&rsquo;s <code>fs</code> secondary tier mirrors every offloaded block to NVMe even when DRAM serves most hits, while finished agents&rsquo; KV blocks remain pinned in DRAM until overwritten by LRU pressure.</li>
    <li><b>Unpaced concurrency and multi-class starvation:</b> Submitting hundreds of heterogeneous agent turns directly into <code>vLLM</code> saturates GPU KV and host offloading queues, whereas naive priority pacing without continuous aging starves background <code>BATCH</code> agents beyond 300&nbsp;s tails.</li>
  </ol>
  <p>This report presents <code>CoPack</code> (<code>CoPack-Agents v0.0.2</code>), a zero-dependency Python systems layer targeting single-node unified-memory Linux hosts (TP=1). We make four contributions: (1) cross-boundary physical memory conservation via OS <code>mmap</code>/<code>munmap</code> KV slabs, <code>BudgetSHM</code>&nbsp;v2, and clean-cache-stripped <code>cgroup v2</code> accounting (&sect;3.1); (2) tier-specialized eviction, proactive <code>PHASE_CLOSED</code> reaping with lock-free dual-pinned compaction, write-on-evict <code>ExclusiveDiskSpillStore</code>, and the <code>copackd</code> proxy with smooth-WFQ pacing (&sect;3.2&ndash;3.3); (3) a transparent five-benchmark live DGX Spark evaluation (E1&ndash;E5) reporting both logical spill and physical <code>dm-2</code> I/O, end-to-end User TTFT alongside Engine TTFT, all class-level regressions, and every experimental confounder (&sect;4&ndash;5); and (4) five generalizable systems lessons distilled from live unified-memory stress testing (&sect;6).</p>

  <h2>2. Problem Statement: Why Static and Naive Co-Location Fails</h2>

  <h3>2.1 The Static Partition Trap</h3>
  <p>Suppose an operator budgets 24.0&nbsp;GiB of host DRAM (outside model weights and GPU KV) for co-located agent sandboxes and offloaded KV cache. In Experiment&nbsp;E1 (<i>N</i>&nbsp;=&nbsp;192, <code>Qwen2.5-Coder-7B</code> FP8), every static split sacrifices a critical dimension: a <b>sandbox-heavy split</b> (16&nbsp;GiB SB / 8&nbsp;GiB KV) keeps sandbox freezes low (236) but drives physical NVMe reads to 233.3&nbsp;GiB (15.2&times; higher than <code>CoPack</code>&rsquo;s logical spill reads and 28.1&times; higher than its physical <code>dm-2</code> reads); a <b>KV-heavy split</b> (6&nbsp;GiB SB / 18&nbsp;GiB KV) suffers 588 freezes and the slowest makespan (615.2&nbsp;s); and a <b>50/50 split</b> (12&nbsp;GiB SB / 12&nbsp;GiB KV) still reads 122.4&nbsp;GiB from NVMe at <i>N</i>&nbsp;=&nbsp;192 while stranding 7.75&nbsp;GiB of idle sandbox DRAM on <code>Qwen2.5-32B-FP8</code> (<i>N</i>&nbsp;=&nbsp;64, where sandboxes peak at 8.25&nbsp;GiB while KV demand hits ~47&nbsp;GiB). Worse, agent fleets shift phase over time between long-context LLM waves and sudden multi-gigabyte sandbox bursts.</p>

  <h3>2.2 Inclusive Write Amplification, Dead KV Zombies, and Unpaced Collapse</h3>
  <p>Even inside an elastic DRAM pool, three secondary pathologies undermine storage endurance and latency stability: (1) <b>Write-through NVMe amplification:</b> Stock <code>vLLM 0.35.0</code>&rsquo;s <code>fs</code> tier mirrors every offloaded block to SSD even when DRAM serves most hits (writing 48.56&nbsp;GiB in E2 Rung&nbsp;1 despite 20.5&nbsp;GiB of proactively reaped DRAM slabs); (2) <b>Dead KV zombies:</b> Exited agents&rsquo; KV blocks occupy DRAM until LRU overwrites them, wasting gigabytes and stalling slab reclamation; and (3) <b>Unpaced concurrency saturation:</b> Submitting 512 concurrent agents straight into <code>vLLM</code> saturates GPU KV (100% peak occupancy) and offloading queues, driving stock <code>vLLM</code> to 345.5&nbsp;s p95 TTFT, 634.7&nbsp;GiB NVMe reads, and 15 timeouts (E5b), whereas rigid priority pacing without smooth aging starves <code>BATCH</code> tails past 313&nbsp;s (E2 Rung&nbsp;4).</p>

  <div class="span-all">
    <div class="fig-box">{fig1}</div>
    <div class="caption"><b>Figure 1:</b> Architecture of <code>CoPack</code> (<code>CoPack-Agents v0.0.2</code>) on single-node unified-memory Linux hardware (TP=1). <code>copackd</code> enforces two-level QoS pacing, smooth WFQ wait-credit aging, and idle-TTL lifecycle tracking. <code>ElasticMemoryOrchestrator</code> enforces strict physical conservation (<i>M</i><sub>sb</sub>(<i>t</i>)&nbsp;+&nbsp;<i>M</i><sub>T1</sub>&nbsp;+&nbsp;<i>M</i><sub>T2,alloc</sub>(<i>t</i>)&nbsp;&le;&nbsp;<i>M</i><sub>total</sub>) via two-phase shrink-before-grow handshakes over <code>BudgetSHM</code>&nbsp;v2, while <code>vLLM</code> runs tier-specialized eviction (<code>low_queue</code> on Tier-1, <code>auto_belady</code> + proactive reap + exclusive disk spill on Tier-2).</div>
  </div>

  <h2>3. Design of CoPack (<code>v0.0.2</code>)</h2>

  <h3>3.1 Elastic <code>mmap</code>/<code>munmap</code> Slab Pool and Two-Phase Conservation</h3>
  <p><code>ElasticRAMSlabTierManager</code> implements <code>vLLM 0.35.0</code>&rsquo;s out-of-tree <code>SecondaryTierManager</code> atop <code>ElasticSlabPool</code>, allocating anonymous OS <code>mmap</code> slabs aligned to each model&rsquo;s exact 256-token KV chunk geometry: 7&nbsp;MiB chunks in 256&nbsp;MiB slabs (98.4% packing) for 7B FP8, 14&nbsp;MiB chunks in 256&nbsp;MiB slabs (98.4% packing) for <code>Qwen2.5-VL-7B</code> BF16, and 32&nbsp;MiB chunks in 512&nbsp;MiB slabs (16/16 slots = 100% packing) for 32B FP8&mdash;avoiding the 37.5% waste naive 128&nbsp;MiB slabs incur on 70B BF16 (80&nbsp;MiB chunks). Calling <code>mm.close()</code> invokes kernel <code>munmap()</code>, immediately dropping <code>vLLM</code>&rsquo;s OS <code>VmRSS</code>.</p>
  <p><b>Per-Slot Pinning, Evacuation, and Drain Rollback:</b> Concurrent I/O threads synchronize via per-slot pins (<code>slot_pins</code>), slab <code>in_flight</code> counters, duplicate-put deduplication (<code>_inflight_puts</code>), and a <code>draining</code> gate. Before unmapping a victim slab, the pool waits for active DMA copies, evacuates high-value survivor chunks into non-draining slabs (or spills under urgent pressure), and calls <code>munmap()</code>. While empty-slab unmapping takes milliseconds, draining actively pinned slabs under saturated 32B/<i>N</i>=512 traffic took 0.21&ndash;2.25&nbsp;s (<code>last_drain_us</code> in E3/E4a/E5b), confirming the need for bounded timeouts and clean rollbacks.</p>
  <p><b><code>BudgetSHM</code> v2 and Shrink-Before-Grow Protocol:</b> Coordinator and engine communicate via a 256-byte shared-memory block split into two 128-byte seqlock cache lines: <b>Line&nbsp;0 (Coordinator &rarr; KV, bytes 0..127)</b> carries <code>line0_seqlock</code>, <code>magic</code>, <code>version</code>, <code>flags</code> (<code>active</code>, <code>drain_urgent</code>), <code>req_seq</code>, <code>target_kv_bytes</code>, <code>sandbox_cap_bytes</code>, <code>total_budget_bytes</code>, <code>kv_pinned_bytes</code>, <code>req_ts_ns</code>, and <code>coord_pid</code>; <b>Line&nbsp;1 (KV &rarr; Coordinator, bytes 128..255)</b> carries <code>line1_seqlock</code>, <code>ack_seq</code>, <code>acked_kv_bytes</code>, <code>used_kv_bytes</code>, <code>active_slabs</code>, 64-bit <code>slab_size_bytes</code> (bytes 168..175), live hit/miss/eviction counters, <code>last_drain_us</code>, and <code>kv_pid</code> (enforcing single-rank TP=1 ownership). Every shift enforces strict physical conservation:</p>

  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body"><i>M</i><sub>sb</sub>(<i>t</i>) &nbsp;+&nbsp; <i>M</i><sub>T1</sub> &nbsp;+&nbsp; <i>M</i><sub>T2,alloc</sub>(<i>t</i>) &nbsp;&le;&nbsp; <i>M</i><sub>total</sub> &emsp; &forall;<i>t</i></div>
      <div class="eq-num">(1)</div>
    </div>
  </div>

  <ul>
    <li><b>Sandbox &rarr; KV (&Delta; slabs):</b> <code>pre_shrink_hook</code> freezes <code>IDLE</code> sandboxes and invokes Linux 6.1+ <code>memory.reclaim</code>; only after the kernel (or <code>post_resize_hook</code>) confirms the tightened cap does the orchestrator publish <i>M</i><sub>T2</sub>&nbsp;+&nbsp;&Delta; to <code>BudgetSHM</code>.</li>
    <li><b>KV &rarr; Sandbox (&Delta; slabs):</b> Publishes <i>M</i><sub>T2</sub>&nbsp;&minus;&nbsp;&Delta; and waits until <code>BudgetSHM</code> verifies <i>both</i> <code>acked_kv_bytes</code>&nbsp;&le;&nbsp;<i>M</i><sub>T2</sub>&nbsp;&minus;&nbsp;&Delta; and physical <code>allocated_kv_bytes</code>&nbsp;&le;&nbsp;<i>M</i><sub>T2</sub>&nbsp;&minus;&nbsp;&Delta; before raising <code>memory.max</code>; on pinned-slot timeout it rolls back cleanly (<code>abort_kv_timeout</code>).</li>
  </ul>
  <p><b>Proportional Burst Control and Clean-Cache Accounting:</b> <code>ElasticMemoryOrchestrator</code> sizes proportional steps &Delta;&nbsp;&isin;&nbsp;[1, <code>max_step_slabs</code>] from <code>waiting_admitters</code>&nbsp;&times;&nbsp;<i>r&#770;</i><sub>sb</sub> or Tier-2 pressure, bypassing cooldown on admission bursts or Linux PSI [16] spikes. Because raw <code>cgroup v2</code> <code>memory.current</code> retains dead clean page cache from exited sandboxes (&sect;6, Lesson&nbsp;3), <code>CgroupV2Controller</code> controls on effective non-reclaimable working memory from <code>memory.stat</code>:</p>

  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body"><i>M</i><sub>eff</sub> &nbsp;=&nbsp; max(&thinsp;<code>anon</code> + <code>shmem</code>,&nbsp; max(0,&nbsp; <code>memory.current</code> &minus; <code>inactive_file</code> &minus; <code>slab_reclaimable</code>)&thinsp;)</div>
      <div class="eq-num">(2)</div>
    </div>
  </div>

  <p>while decoupling Tier-2 DRAM expansion from GPU HBM occupancy whenever a live Tier-2 peer is attached (&sect;6, Lesson&nbsp;4).</p>

  <h3>3.2 Tier-Specialized Eviction, Proactive Reaping, and Exclusive Spill</h3>
  <p><b>Tier-Specialized Eviction:</b> Tier-1 is a transient DMA gateway that must protect imminent <code>PHASE_THINKING</code> transfers, while Tier-2 is a multi-gigabyte retention cache preserving <code>PHASE_ACTING</code> contexts across turns. <code>CoPack</code> assigns <code>low_queue</code> on Tier-1 and <code>auto_belady</code> [9] on Tier-2 (enabled automatically when elastic Tier-2 is configured), preventing the <i>Two-Tier Policy Inversion</i> pathology analyzed in &sect;6 (Lesson&nbsp;1).</p>
  <p><b>Proactive Reaping and Lock-Free Compaction:</b> <code>PhaseAwareCachePolicy</code> maintains an <i>O</i>(<i>k</i><sub>agent</sub>) inverted index (<code>_agent_to_keys</code>) and bounded <code>_closed_history</code>. Every 0.25&nbsp;s, the watcher checks <code>PhaseMapSHM</code>&rsquo;s sequence counter in ~20&nbsp;ns (even in standalone <code>copackd</code> mode without <code>BudgetSHM</code>): (1) <b>Proactive Reap</b> evicts exclusive chunks owned by <code>PHASE_CLOSED</code> agents while preserving <code>PHASE_SHARED</code> prefix blocks; (2) <b>Dual-Pinned Compaction</b> relocates live chunks out of sparse slabs (&lt;50% full) outside the global lock during <code>memcpy</code> and immediately <code>munmap()</code>s emptied slabs.</p>
  <p><b>Exclusive Write-on-Evict Disk Spill (<code>ExclusiveDiskSpillStore</code>):</b> Replacing <code>vLLM</code>&rsquo;s inclusive <code>fs</code> tier, writes occur strictly on live Tier-2 DRAM eviction (zero write amplification for DRAM hits or closed chunks), using monotonic generation IDs (<code>&lt;hash&gt;.&lt;gen&gt;.kv</code>), exact length checks, normalized <code>PHASE_SHARED</code> owner preservation, and startup orphan sweeping. To prevent transient double-memory heap spikes during urgent shrinks, a 256&nbsp;MiB pending-RAM cap sheds excess async spills under backpressure (firing 6&times; in E4a and 213&times; in E5b with 0 OOMs). Hardened <code>v0.0.2</code> adds <code>posix_fadvise(POSIX_FADV_DONTNEED)</code> after spill reads and writes to bypass host page cache; our DGX Spark runs predated this flag, so &sect;5 and &sect;7 disclose both logical spill bytes and physical <code>dm-2</code> bytes explicitly.</p>

  <h3>3.3 Smooth-WFQ Admission Pacing and <code>copackd</code> Proxy</h3>
  <p><b>Two-Level Band Priority with Smooth WFQ Aging:</b> <code>QueuePacingGate</code> caps in-flight concurrency at <i>C</i>(<i>t</i>)&nbsp;&isin;&nbsp;[<i>C</i><sub>min</sub>, <i>C</i><sub>max</sub>] (with optional queue-depth or TCP Vegas [12] adaptation). Per-band slot caps grant <i>C</i>(<i>t</i>)&nbsp;+&nbsp;<i>R</i><sub>high</sub> slots to <code>HIGH</code>, <i>C</i>(<i>t</i>) to <code>NORMAL</code>, and max(min(<i>C</i><sub>min</sub>, <i>C</i>(<i>t</i>)),&nbsp;<i>C</i>(<i>t</i>)&nbsp;&minus;&nbsp;<i>H</i><sub>batch</sub>) to un-aged <code>BATCH</code> (preserving <code>batch_headroom</code> <i>H</i><sub>batch</sub>). Waiters belong to band (<code>eff_qos</code>, <code>eff_warm</code>) with <code>qos_rank</code>&nbsp;&isin;&nbsp;{{0:<code>HIGH</code>, 1:<code>NORMAL</code>, 2:<code>BATCH</code>}} and <code>warm_rank</code>&nbsp;&isin;&nbsp;{{0:warm, 1:cold}}. Inspired by WFQ/GPS [10, 11], once wait time <i>w<sub>i</sub></i>&nbsp;=&nbsp;<i>t</i>&nbsp;&minus;&nbsp;<i>t</i><sub>arr,<i>i</i></sub> reaches <i>W</i><sub>batch</sub> or <i>W</i><sub>cold</sub>, the waiter promotes into warm-<code>NORMAL</code> band (1, 0) with continuous wait credit:</p>

  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body">
        <i>c<sub>i</sub></i>(<i>t</i>) = <i>w<sub>i</sub></i> (warm <code>NORMAL</code>) &nbsp;|&nbsp; <i>w<sub>i</sub></i> &minus; <i>W</i><sub>cold</sub> (aged cold <code>NORMAL</code>, <i>w<sub>i</sub></i> &ge; <i>W</i><sub>cold</sub>) &nbsp;|&nbsp; <i>w<sub>i</sub></i> &minus; <i>W</i><sub>batch</sub> (aged <code>BATCH</code>, <i>w<sub>i</sub></i> &ge; <i>W</i><sub>batch</sub>)
      </div>
      <div class="eq-num">(3)</div>
    </div>
  </div>

  <p>Within any band containing aged waiters, dispatch sorts by descending <i>c<sub>i</sub></i>(<i>t</i>) (1&nbsp;ms quantized, ties broken by VFT <code>priority</code> and FIFO <code>seq</code>); purely un-aged bands sort strictly by (<code>priority</code>, <code>seq</code>). This eliminates discontinuous timeout-cliff jumps while exposing <i>W</i><sub>batch</sub> as an explicit fairness-vs-spill Pareto knob. Slot leases use <code>BaseException</code>-safe cleanup.</p>
  <p><b>OpenAI Proxy (<code>copackd</code>) &amp; Multimodal Lifecycle Tracking:</b> <code>copackd</code> wraps this gate in a zero-client-change HTTP/SSE proxy with: (1) base64-free multimodal token estimation (<b>85 low / 512 default / 1024 high</b> ViT tile tokens) avoiding 100&times;&ndash;500&times; screenshot SRPF distortion; (2) rolling-prefix warm detection (<code>msgs[:2]</code>) distinguishing rolling GUI screenshots from growing RAG/coding turns; and (3) automatic <code>idle_close_ttl_s</code> reaping for stateless API monitors.</p>
  <p><b>Portability Architecture (Unit-Tested Only):</b> Pluggable adapters&mdash;<code>SGLangAdapter</code> [3], <code>LlamaCppAdapter</code> [17], and <code>PortablePosixDriver</code> (Linux <code>/proc</code> / macOS <code>proc_listchildpids</code>)&mdash;are verified strictly via unit tests against mock stubs and synthetic child processes. <i>All live hardware evaluations run exclusively on Linux NVIDIA DGX Spark with <code>vLLM 0.35.0</code></i>; live SGLang, llama.cpp, AMD Strix Halo, and Apple Silicon evaluations remain future work.</p>

  <h2>4. Evaluation Methodology</h2>
  <p>All experiments run on a single-node <b>NVIDIA DGX Spark</b> (GB10 Blackwell, 121&nbsp;GiB unified LPDDR5X, 0&nbsp;B swap, 20 ARM64 Grace cores, Ubuntu Linux, <code>cgroup v2</code>) serving Docker <code>vllm/vllm-openai:v0.35.0</code> (TP=1, <code>--enable-prefix-caching</code>, <code>--enforce-eager</code>). All 62/62 unit/hardening tests pass on Spark ARM64 (12.0&nbsp;s). Between runs, containers, <code>/dev/shm/*</code>, and <code>/workspace/kvcache*</code> are wiped cleanly. Coding fleets execute real AST-indexed Python <code>pytest</code> mutations across four cloned OSS repos (<code>click</code>, <code>flask</code>, <code>requests</code>, <code>httpx</code>) inside a zero-swap cgroup slice with SHA-256 verification (running a deterministic turn script rather than executing LLM-generated patches).</p>
  <p><b>Measurement Controls &amp; Explicit Caveats:</b> (1) <i>Matched Host Pools &amp; Buffered Spill Page-Cache Caveat:</i> Nominal host RAM (<i>M</i><sub>sb</sub>&nbsp;+&nbsp;<i>M</i><sub>T1</sub>&nbsp;+&nbsp;<i>M</i><sub>T2</sub>) is held identical across conditions, but Docker ran uncapped on the 121&nbsp;GiB host while <code>ExclusiveDiskSpillStore</code> used buffered POSIX I/O during these runs. Linux host page cache therefore served substantial spill reads in E1, E3, and E4a (whereas E2-R4 and E5a had 0 spills = zero confounder); we report <b>both</b> logical <code>spill_stats</code> GiB and physical <code>dm-2</code> GiB everywhere. (2) <i>Device-Mapper &amp; Unified-Memory Telemetry:</i> <code>findmnt</code> + <code>/sys/block/dm-*/dm/name</code> resolves exact <code>dm-2</code> physical NVMe bytes, and <code>/proc/&lt;pid&gt;/status</code> <code>VmRSS</code> + <code>memory.stat</code> replace GB10&rsquo;s <code>[N/A]</code> discrete VRAM readings in <code>nvidia-smi</code>. (3) <i>Full Latency Decomposition &amp; Timeout Caveat:</i> Every table reports both <code>Engine TTFT</code> and end-to-end <code>User TTFT</code> alongside <code>gate_wait</code> and per-QoS classes; we explicitly disclose that <code>pacing_gate.acquire()</code> ran outside the 600&nbsp;s HTTP socket timeout and Static 50/50 ran paced in E1 but unpaced in E4a/E5b.</p>

  <h2>5. Experimental Results</h2>

  <h3>5.1 E1: Strictly Matched 24 GiB Static vs. Elastic Comparison (<i>N</i>&nbsp;=&nbsp;192)</h3>
  <p>Table&nbsp;1 and Fig.&nbsp;2(a) evaluate six matched 24.0&nbsp;GiB configurations on <code>Qwen2.5-Coder-7B-Instruct</code> [13] FP8 (<code>--gpu-memory-utilization 0.16</code>, 858 turns, 24.66&nbsp;GiB nominal SB RAM, <code>seed=42</code>; all six runs 192/192 verified, 0 errors, 0 OOMs). In E1, all three Static splits ran with <code>QueuePacingGate</code> enabled (<code>gate_wait</code> p95 = 78.1&ndash;80.7&nbsp;s), while <code>Elastic-Basic</code> ran unpaced. Relative to Stock <code>vLLM</code>, <code>CoPack (Full)</code> cuts logical KV disk reads by <b>84.9%</b> (101.83&nbsp;&rarr;&nbsp;15.39&nbsp;GiB; physical <code>dm-2</code> reads &minus;92.1% from 105.13&nbsp;&rarr;&nbsp;8.30&nbsp;GiB, where ~10.3&nbsp;GiB of buffered spill reads hit host page cache), physical NVMe writes by <b>35.1%</b> (42.31&nbsp;&rarr;&nbsp;27.44&nbsp;GiB), engine TTFT p50/p95 by <b>11.8&times;/7.4&times;</b> (20.5/80.4&nbsp;&rarr;&nbsp;1.7/10.8&nbsp;s), and <code>HIGH</code> p50/p95 by <b>12.0&times;/10.6&times;</b> (20.5/83.8&nbsp;&rarr;&nbsp;1.7/7.9&nbsp;s), serving 213.9&nbsp;GiB from Tier-2 (79.4% vLLM offload hit rate, 0 lookup-to-load races), reaping 4,064 chunks, freeing 47 reaped slabs (47 total, 11.75&nbsp;GiB), and leaving 0&nbsp;B on disk.</p>
  <p><b>Honest Trade-Offs vs. Stock <code>vLLM</code>:</b> Moving queueing delay to <code>QueuePacingGate</code> (<code>gate_wait</code> p50/p95 = 18.2/90.9&nbsp;s) plus copying 213.9&nbsp;GiB through Tier-1&harr;Tier-2 DRAM regresses end-to-end metrics relative to uncontended Stock: makespan +6.5% (549.6&nbsp;&rarr;&nbsp;585.3&nbsp;s), throughput &minus;8.5% (151.3&nbsp;&rarr;&nbsp;138.5&nbsp;tok/s), User TTFT p50/p95 from 20.5/80.4&nbsp;s to 20.9/93.8&nbsp;s (+16.6% p95), <code>BATCH</code> p95 +43.8% (77.6&nbsp;&rarr;&nbsp;111.7&nbsp;s), and freezes +41.7% (477&nbsp;&rarr;&nbsp;676). Against all three static splits, however, <code>CoPack</code> achieves faster makespan (585.3 vs. 597.0&ndash;615.2&nbsp;s) and 85.0%&ndash;93.4% lower logical KV disk reads.</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 1 (E1):</b> Strictly matched 24.0&nbsp;GiB host pool at <i>N</i>&nbsp;=&nbsp;192 (858 turns, <code>Qwen2.5-Coder-7B</code> FP8, 192/192 verified, 0 errors, 0 OOMs).</div>
      <table>
        <thead>
          <tr>
            <th>Condition (24.0 GiB matched)</th>
            <th>Makespan</th>
            <th>Eng p50/p95</th>
            <th>User p50/p95</th>
            <th>Gate p50/p95</th>
            <th>HIGH p50/p95</th>
            <th>BATCH p95</th>
            <th>dm-2 R/W (Spill R/W)</th>
            <th>T2 Read</th>
            <th>Frz</th>
            <th>Shf</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Stock <code>vLLM</code> (12G SB / 12G T1 + <code>fs</code>)</td><td><b>549.6 s</b></td><td>20.5 / 80.4 s</td><td>20.5 / <b>80.4 s</b></td><td>0.0 / 0.0 s</td><td>20.5 / 83.8 s</td><td><b>77.6 s</b></td><td>105.1 / 42.3 G (<code>fs</code>: 101.8 R)</td><td>0.0 G</td><td>477</td><td>0</td></tr>
          <tr><td>Static 50/50 (12G SB / 4G+8G + <code>fs</code>)</td><td>599.6 s</td><td>4.6 / 26.1 s</td><td>14.9 / 94.4 s</td><td>3.3 / 80.6 s</td><td>2.1 / 4.4 s</td><td>108.3 s</td><td>122.4 / 40.7 G (<code>fs</code>: 120.4 R)</td><td>151.1 G</td><td>356</td><td>0</td></tr>
          <tr><td>Static KV-Hvy (6G SB / 4G+14G + <code>fs</code>)</td><td>615.2 s</td><td>4.7 / 21.8 s</td><td>14.1 / 91.5 s</td><td>4.6 / 78.1 s</td><td>2.0 / <b>4.3 s</b></td><td>112.2 s</td><td>107.7 / 45.3 G (<code>fs</code>: 102.4 R)</td><td>217.1 G</td><td>588</td><td>0</td></tr>
          <tr><td>Static SB-Hvy (16G SB / 4G+4G + <code>fs</code>)</td><td>597.0 s</td><td>4.3 / 23.1 s</td><td>13.3 / 90.7 s</td><td>3.1 / 80.7 s</td><td>1.9 / 4.4 s</td><td>105.2 s</td><td>233.3 / 39.8 G (<code>fs</code>: 232.0 R)</td><td>72.0 G</td><td><b>236</b></td><td>0</td></tr>
          <tr><td>Elastic-Basic (<code>step=1</code>, lazy, <code>fs</code>, unpaced)</td><td>590.5 s</td><td>8.3 / 102.7 s</td><td><b>8.3</b> / 102.7 s</td><td>0.0 / 0.0 s</td><td>2.6 / 5.0 s</td><td>252.1 s</td><td>26.0 / 47.9 G (<code>fs</code>: 18.2 R)</td><td>206.3 G</td><td>621</td><td>32</td></tr>
          <tr class="hl"><td>CoPack (Full)</td><td>585.3 s</td><td><b>1.7 / 10.8 s</b></td><td>20.9 / 93.8 s</td><td>18.2 / 90.9 s</td><td><b>1.7</b> / 7.9 s</td><td>111.7 s</td><td><b>8.3* / 27.4 G</b> (15.4 / 15.4)</td><td>213.9 G</td><td>676</td><td><b>9</b></td></tr>
        </tbody>
      </table>
      <div class="tbl-note">*Buffered spill files benefited from Linux host page cache (~10.3&nbsp;GiB of <code>CoPack</code>&rsquo;s 15.39&nbsp;GiB logical spill reads avoided <code>dm-2</code>); logical KV read reduction vs. Stock <code>fs</code> (101.83&nbsp;GiB) is &minus;84.9%.</div>
    </div>
    <div class="fig-box">{fig2}</div>
    <div class="caption"><b>Figure 2:</b> Experiment E1 (<i>N</i>&nbsp;=&nbsp;192, matched 24.0&nbsp;GiB pool) and apples-to-apples Two-Tier Policy Inversion evidence. (a) <code>CoPack (Full)</code> cuts logical KV disk reads by 84.9% (101.8&nbsp;&rarr;&nbsp;15.4&nbsp;GiB) and physical <code>dm-2</code> reads by 92.1% (105.1&nbsp;&rarr;&nbsp;8.3&nbsp;GiB, with buffered page-cache disclosure). (b) Apples-to-apples <code>Static 50/50</code> v1 (1.5&nbsp;GiB Tier-1 <code>auto_belady</code>) vs. v2 (4.0&nbsp;GiB Tier-1 <code>low_queue</code>): &minus;67.8% evictions, &minus;40.6% makespan, &minus;53.4% NVMe reads (both T1 size and policy changed simultaneously; &sect;6, Lesson&nbsp;1).</div>
  </div>

  <h3>5.2 E2: Single-Factor Mechanism Ablation</h3>
  <p>Table&nbsp;2 and Fig.&nbsp;3 add one mechanism per rung from R0 (<code>Elastic-Basic</code>) to R5 (<code>CoPack</code>) on the identical <i>N</i>&nbsp;=&nbsp;192 workload (all 6 rungs 0 errors; R0 and R5 are reused from the E1 run 5.5&nbsp;h earlier on the same host/seed while R1&ndash;R4 ran sequentially). Five isolated causal effects emerge: (1) <b>Proactive Reap + Compact (R0&rarr;R1)</b> cuts Tier-2 evictions 9.3&times; (3,070&nbsp;&rarr;&nbsp;331), reaps 4,349 chunks, and frees 82 slabs (20.5&nbsp;GiB), yet inclusive <code>fs</code> still writes 48.56&nbsp;GiB to SSD; (2) <b>Exclusive Spill (R1&rarr;R2)</b> slashes physical NVMe writes <b>&minus;71.0%</b> (48.56&nbsp;&rarr;&nbsp;14.07&nbsp;GiB, logical 2.81&nbsp;GiB) and logical KV reads <b>&minus;82.5%</b> (16.04&nbsp;&rarr;&nbsp;2.81&nbsp;GiB; <code>dm-2</code> &minus;64.7%) at 100% hit rate; (3) <b>Proportional Steps (R2&rarr;R3)</b> cuts shifts <b>3.56&times;</b> (32&nbsp;&rarr;&nbsp;9) and lifts warm KV speedup to 13.72&times;; (4) <b>QueuePacingGate Unaged (R3&rarr;R4)</b> bounds peak active KV to <b>12.24&nbsp;GiB</b> (12,530&nbsp;MiB) and achieves <b>0 evictions and 0 KV spills</b>&mdash;a completely page-cache-free result cutting <code>dm-2</code> I/O to 3.19/5.10&nbsp;GiB (&minus;97.0% read / &minus;88.0% write vs. Stock)&mdash;at the cost of spiking User p95 to 139.0&nbsp;s and starving <code>BATCH</code> p95 to 313.3&nbsp;s; and (5) <b>Smooth WFQ Aging (R4&rarr;R5)</b> cuts <code>BATCH</code> p95 <b>&minus;64.3%</b> (313.3&nbsp;&rarr;&nbsp;111.7&nbsp;s), lowers User p95 (139.0&nbsp;&rarr;&nbsp;93.8&nbsp;s), and reaches the fastest makespan (585.3&nbsp;s), while raising User p50 (4.44&nbsp;&rarr;&nbsp;20.91&nbsp;s), freezes (355&nbsp;&rarr;&nbsp;676), and exclusive spills (0&nbsp;&rarr;&nbsp;2,252, 15.39&nbsp;GiB logical).</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 2 (E2):</b> Six-rung single-factor mechanism ablation (<i>N</i>&nbsp;=&nbsp;192, matched 24.0&nbsp;GiB pool, 192/192 verified, 0 errors across all rungs).</div>
      <table>
        <thead>
          <tr>
            <th>Ablation Rung</th>
            <th>Makespan</th>
            <th>Eng p50/p95</th>
            <th>User p50/p95</th>
            <th>Gate p95</th>
            <th>HIGH p50/p95</th>
            <th>BATCH p95</th>
            <th>dm-2 R/W (Spill R/W)</th>
            <th>T2 Evict / Spill</th>
            <th>Reap / Slabs</th>
            <th>Shf</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>R0: Elastic-Basic (<code>step=1</code>, lazy, <code>fs</code>)</td><td>590.5 s</td><td>8.31 / 102.7 s</td><td>8.31 / 102.7 s</td><td>0.0 s</td><td>2.56 / 4.99 s</td><td>252.1 s</td><td>26.0 / 47.9 G (<code>fs</code>: 18.2 R)</td><td>3,070 / <code>fs</code></td><td>0 / 0</td><td>32</td></tr>
          <tr><td>R1: +Reap &amp; Compact</td><td>625.6 s</td><td>10.50 / 84.9 s</td><td>10.50 / <b>84.9 s</b></td><td>0.0 s</td><td>2.42 / 5.23 s</td><td>263.4 s</td><td>24.4 / 48.6 G (<code>fs</code>: 16.0 R)</td><td>331 / <code>fs</code></td><td>4,349 / 82</td><td>32</td></tr>
          <tr><td>R2: +Exclusive Spill</td><td>605.2 s</td><td>9.24 / 93.0 s</td><td>9.24 / 93.0 s</td><td>0.0 s</td><td>1.79 / <b>3.85 s</b></td><td>251.9 s</td><td>8.6 / 14.1 G (2.8 / 2.8)</td><td>417 / 411 (100%)</td><td>4,480 / 78</td><td>32</td></tr>
          <tr><td>R3: +Proportional Steps</td><td>592.1 s</td><td>8.01 / 87.1 s</td><td>8.01 / 87.1 s</td><td>0.0 s</td><td>2.08 / 4.13 s</td><td>246.7 s</td><td>7.7 / 12.5 G (2.3 / 2.5)</td><td>361 / 358 (93%)</td><td>4,126 / 74</td><td><b>9</b></td></tr>
          <tr><td>R4: +Pacing (Unaged)</td><td>614.6 s</td><td><b>1.44 / 9.4 s</b></td><td><b>4.44</b> / 139.0 s</td><td>138.0 s</td><td><b>1.38</b> / 4.93 s</td><td>313.3 s</td><td><b>3.2 / 5.1 G (0 / 0)</b></td><td><b>0 / 0</b></td><td>5,004 / <b>90</b></td><td><b>9</b></td></tr>
          <tr class="hl"><td>R5: +Smooth WFQ (CoPack)</td><td><b>585.3 s</b></td><td>1.73 / 10.8 s</td><td>20.91 / 93.8 s</td><td>90.9 s</td><td>1.70 / 7.91 s</td><td><b>111.7 s</b></td><td>8.3* / 27.4 G (15.4 / 15.4)</td><td>2,340 / 2,252 (99.96%)</td><td>4,064 / 47</td><td><b>9</b></td></tr>
        </tbody>
      </table>
      <div class="tbl-note">All released slabs in E2 were reaped slabs (0 shrink-drained). *See Table&nbsp;1 for R5 buffered spill page-cache disclosure; R4 has 0 spills (zero page-cache confounder).</div>
    </div>
    <div class="fig-box">{fig3}</div>
    <div class="caption"><b>Figure 3:</b> Experiment E2 single-factor mechanism ablation across R0&ndash;R5. (a) Exclusive spill (R1&rarr;R2) eliminates write-through duplication (&minus;71.0% <code>dm-2</code> writes), proportional control (R3) cuts shifts 3.6&times;, and unaged pacing (R4) hits 0 evictions and 0 KV spills. (b) Full latency decomposition showing both User p95 and Engine p95: unaged pacing spikes User p95 to 139&nbsp;s and starves <code>BATCH</code> to 313&nbsp;s, whereas smooth WFQ aging (R5) cuts <code>BATCH</code> p95 by 64.3%, lowers User p95 to 93.8&nbsp;s, and reaches the fastest makespan (585.3&nbsp;s).</div>
  </div>

  <h3>5.3 E3: Live 3-Wave Bidirectional Phase-Shift Burst</h3>
  <p>Experiment E3 tests bidirectional breathing in a matched 24.0&nbsp;GiB pool (4&nbsp;GiB T1 + 20&nbsp;GiB shared, init 12&nbsp;GiB SB / 8&nbsp;GiB T2, min SB 3&nbsp;GiB, orchestrator cadence 1.0&nbsp;s cooldown / 0.4&nbsp;s poll): Wave&nbsp;1 launches 56 long-context LLM agents (48 close, 8 stay hot); Wave&nbsp;2 launches 80 real AST/<code>pytest</code> coding sandboxes (nominal 14.4&nbsp;GiB aggregate) alongside the 8 survivors; Wave&nbsp;3 launches 56 new LLM agents. All three runs finish with 0 errors, 0 OOMs, and 0 conservation violations (Fig.&nbsp;4).</p>
  <p><b>Verified Bidirectional Breathing (3.0&nbsp;&harr;&nbsp;17.0&nbsp;GiB):</b> During Wave&nbsp;1, <code>CoPack</code> shifted 9&nbsp;GiB SB&rarr;KV in <b>four 2&nbsp;GiB plus one 1&nbsp;GiB</b> proportional steps (8&rarr;10&rarr;12&rarr;14&rarr;16&rarr;17&nbsp;GiB, <i>t</i>=44.9&rarr;87.3&nbsp;s), driving <code>vLLM</code> OS RSS from 6.51&rarr;23.83&nbsp;GiB and peaking at <b>27.62&nbsp;GiB</b> (<i>t</i>=146.9&nbsp;s). Before Wave&nbsp;2 began at <i>t</i>=169.1&nbsp;s, proactive reaping had purged closed Wave-1 KV to 3.14&nbsp;GiB (14.43&nbsp;GiB RSS). Within <b>4.2&nbsp;s</b> (<i>t</i>=169.1&rarr;173.3&nbsp;s, 7 steps), <code>sb_cap</code> swung 3.0&rarr;17.0&nbsp;GiB while Tier-2 shrank to 3.0&nbsp;GiB; RSS stepped <b>14.43&nbsp;&rarr;&nbsp;13.82&nbsp;GiB</b> during the 4.2&nbsp;s swing and reached 12.26&nbsp;GiB at <i>t</i>=173.9&nbsp;s after an emergency shrink triggered one safe <code>abort_kv_timeout</code> rollback on pinned chunks (<code>last_drain_us</code> = 2.25&nbsp;s), executing 2 live survivor <code>hot_evacuations</code> with 0 lookup-to-load races (63.2% vLLM offload hit rate). Wave&nbsp;3 shifted memory back to 17.0&nbsp;GiB KV (12 SB&rarr;KV and 7 KV&rarr;SB shifts; 4,037 reaped chunks; <b>104 reaped + 8 shrink-drained = 112 total slabs</b> / 28.0&nbsp;GiB freed). At exit, 42 spilled chunks (294&nbsp;MiB / 308&nbsp;MB) remained in the spill directory.</p>
  <p><b>NVMe/Makespan Savings &amp; Honest E3 Limitations:</b> Against <code>Static 50/50</code> (369.2&nbsp;s, 75.60/41.07&nbsp;GiB <code>dm-2</code> R/W), <code>CoPack</code> cuts total makespan <b>&minus;8.4%</b> (338.3&nbsp;s; Wave&nbsp;1 &minus;10.4% from 188.5&rarr;168.8&nbsp;s, Wave&nbsp;3 &minus;6.7% from 171.9&rarr;160.5&nbsp;s), logical KV reads <b>&minus;90.8%</b> (75.60&rarr;6.92&nbsp;GiB; physical <code>dm-2</code> &minus;99.3% to 0.53&nbsp;GiB because &gt;92% of spill reads hit host page cache), and logical/physical writes &minus;77.2%/&minus;85.8% (41.07&rarr;9.38&nbsp;GiB logical / 5.82&nbsp;GiB <code>dm-2</code>). Crucially, our <code>spark_phase_shift_bench.py</code> harness had a TTFT logging bug that dropped <code>gate_wait</code> inside paced <code>CoPack</code> (logging engine-only TTFT 7.15/4.20&nbsp;s vs. unpaced User TTFT 36.3/32.5&nbsp;s on Static); we therefore make <i>no</i> User TTFT speedup claim in E3 (fixed in <code>v0.0.2</code>). Moreover, Wave&nbsp;2 lasted only <b>8.8&ndash;9.0&nbsp;s</b> (2.7% of the run) with trace <code>sb_cur</code> peaking at <b>5.23&nbsp;GiB</b> (6.78&nbsp;GiB cgroup peak), and <code>Static 50/50</code> beat <code>CoPack</code> on Wave-2 freezes (18 vs. 27), wake p95 (5.04 vs. 6.93&nbsp;s), hot-survivor TTFT p50 (573 vs. 863&nbsp;ms), and peak live sandboxes (50 vs. 31) because its 12&nbsp;GiB sandbox cap was pre-allocated whereas <code>CoPack</code> grew reactively from 3&nbsp;GiB (still beating <code>Elastic-Basic</code>&rsquo;s 44 freezes and 9.11&nbsp;s wake p95). E3 also omitted Stock <code>vLLM</code>.</p>

  <div class="span-all">
    <div class="fig-box">{fig4}</div>
    <div class="caption"><b>Figure 4:</b> Experiment E3 live 3-wave bidirectional KV&harr;Sandbox breathing on DGX Spark (24.0&nbsp;GiB matched pool). (a) Sub-second trace of <code>CoPack (Full)</code> showing full-range 3.0&nbsp;&harr;&nbsp;17.0&nbsp;GiB swings and measured <code>vLLM</code> OS RSS dropping with <code>munmap()</code>. (b) Honest outcome comparison across <code>Static 50/50</code>, <code>Elastic-Basic</code>, and <code>CoPack (Full)</code> (omitting W1/W3 TTFT due to the harness&rsquo;s engine-only TTFT bug).</div>
  </div>

  <h3>5.4 E4: Generality Across 32B Models (E4a) and Live Multimodal VLMs (E4b)</h3>
  <p><b>E4a (<code>RedHatAI/Qwen2.5-32B-Instruct-FP8-dynamic</code> [14], 64 layers, 32&nbsp;MiB KV blocks):</b> At 4.6&times; larger KV per token than 7B, <i>N</i>&nbsp;=&nbsp;64 agents (270 turns) generate ~47&nbsp;GiB KV inside a matched 32.0&nbsp;GiB host pool (<code>--gpu-memory-utilization 0.36</code>) while sandboxes peak at only <b>8.25&nbsp;GiB</b> (8,450&nbsp;MiB, stranding <b>7.75&nbsp;GiB</b> under static 50/50). <code>CoPack</code> (512&nbsp;MiB slabs = 16 exact 32&nbsp;MiB slots) expanded Tier-2 to 24&nbsp;GiB (13 SB&rarr;KV / 2 KV&rarr;SB shifts), served <b>2.80&nbsp;TiB</b> (2,869.56&nbsp;GiB) from Tier-2 DRAM (91,544 hits, 0 lookup-to-load races, 71.3% vLLM offload hit rate vs. Stock&rsquo;s 75.7%, and 6 backpressure-dropped spills), reaped 1,484 chunks, and released <b>61 reaped + 4 shrink-drained = 65 total slabs</b> (32.5&nbsp;GiB). Against Stock <code>vLLM</code>, <code>CoPack</code> cut logical KV reads <b>&minus;83.3%</b> (262.94&rarr;43.81&nbsp;GiB; physical <code>dm-2</code> &minus;97.7% to 6.17&nbsp;GiB, with 85.9% / 37.64&nbsp;GiB of spill reads absorbed by Linux page cache), Engine p50 5.4&times; (134.3&rarr;24.9&nbsp;s), and <code>HIGH</code> p50/p95 <b>19.0&times;/6.6&times;</b> (136.5/254.8&rarr;7.2/38.6&nbsp;s). Honest trade-offs vs. Stock: +11.3% makespan (1,585.8&rarr;1,765.4&nbsp;s), &minus;10.3% throughput (23.2&rarr;20.8&nbsp;tok/s), GPU util 95.9%&rarr;89.1%, +6.3% User p95 (240.0&rarr;255.2&nbsp;s, <code>gate_wait</code> p50/p95 = 73.7/231.8&nbsp;s), +24.4% <code>BATCH</code> p95 (234.2&rarr;291.3&nbsp;s), and 0&rarr;182 freezes. Crucially, <code>Static 50/50</code>&rsquo;s 13 timeouts reflect a confounder: it ran <i>unpaced</i> with a 4&nbsp;GiB T1 (112,038 T1 evictions, starving <code>BATCH</code> past the 600&nbsp;s HTTP timeout), whereas <code>CoPack</code>&rsquo;s gate wait sat outside the 600&nbsp;s timeout.</p>
  <p><b>E4b (<code>Qwen/Qwen2.5-VL-7B-Instruct</code> [15] via standalone <code>copackd</code>):</b> Serving 88 non-coding agents (12 GUI browser agents with unique 224&times;224 PNG base64 screenshots, 24 RAG analysts, 16 stateless API monitors, 12 <code>HIGH</code> alerts, 24 <code>BATCH</code> jobs) with zero client edits, standalone <code>copackd</code> (no <code>BudgetSHM</code>) cuts <code>HIGH</code> p50/p95 <b>31.0&times;/25.4&times;</b> (32.5/33.5&rarr;1.05/1.32&nbsp;s), holds <code>RAG</code> p50 flat (7.2&nbsp;s), closes 88/88 sessions via explicit DELETE and benchmark <code>idle_close_ttl_s=4.0&nbsp;s</code> (vs. 300&nbsp;s default), and reaps 128 of 448 VLM KV chunks (7 slabs / 1.75&nbsp;GiB freed; 320 chunks still resident at exit). However, reserving 8 of <code>max_inflight=16</code> slots for <code>HIGH</code> while prioritizing warm <code>RAG</code> and aged <code>BATCH</code> regressed cold/rolling <code>NORMAL</code> classes severely: <b><code>GUI</code> p50 regressed 5.7&times;</b> (3.0&rarr;17.4&nbsp;s), <b><code>API</code> p50 regressed 45.7&times;</b> (0.77&rarr;35.1&nbsp;s), <b><code>NORMAL</code> p50 regressed 1.72&times;</b> (4.8&rarr;8.3&nbsp;s), <code>BATCH</code> p95 rose +11.2% (34.1&rarr;37.9&nbsp;s), and net active makespan (excluding 4.5&nbsp;s TTL sleep) rose <b>+8.6%</b> (52.8&rarr;57.3&nbsp;s). We also disclose that <code>CoPack Proxy</code> uses the post-reaper-fix run (17:33Z) paired with the earlier <code>Direct vLLM</code> run (15:42Z).</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 3 (E4):</b> Generality across <code>Qwen2.5-32B-FP8</code> (E4a, <i>N</i>&nbsp;=&nbsp;64, 32.0&nbsp;GiB matched pool) and live multimodal <code>Qwen2.5-VL-7B</code> via standalone <code>copackd</code> (E4b, 88 agents, 20&nbsp;GiB KV pool), showing full User TTFT and class regressions.</div>
      <table>
        <thead>
          <tr>
            <th>E4a: 32B FP8 (32.0 GiB matched)</th>
            <th>OK/Err</th>
            <th>Makespan</th>
            <th>Eng p50/p95</th>
            <th>User p50/p95</th>
            <th>Gate p95</th>
            <th>HIGH p50/p95</th>
            <th>BATCH p95</th>
            <th>dm-2 R/W (Spill R/W)</th>
            <th>Shf</th>
            <th>Reap/Tot</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Stock <code>vLLM</code> (16G/16G + <code>fs</code>)</td><td>64/64 (0)</td><td><b>1,585.8 s</b></td><td>134.3 / 240.0 s</td><td>134.3 / <b>240.0 s</b></td><td>0.0 s</td><td>136.5 / 254.8 s</td><td><b>234.2 s</b></td><td>262.9 / 53.9 G (<code>fs</code>: 262.9 R)</td><td>0/0</td><td>0 / 0</td></tr>
          <tr class="warn"><td>Static 50/50<sup>&dagger;</sup> (16G/4G+12G + <code>fs</code>)</td><td>51/64 (13)</td><td>1,980.7 s</td><td>120.9 / 240.7 s</td><td>120.9 / 240.7 s</td><td>0.0 s</td><td><b>6.6 / 15.9 s</b></td><td>6.7 s<sup>&dagger;</sup></td><td>996.1 / 46.4 G (<code>fs</code>: 996.1 R)</td><td>0/0</td><td>0 / 0</td></tr>
          <tr class="hl"><td>CoPack (Full, 512M slabs)<sup>&dagger;</sup></td><td><b>64/64 (0)</b></td><td>1,765.4 s</td><td><b>24.9 / 113.4 s</b></td><td><b>127.1</b> / 255.2 s</td><td>231.8 s</td><td>7.2 / 38.6 s</td><td>291.3 s</td><td><b>6.2* / 39.7 G</b> (43.8 / 47.0)</td><td><b>13/2</b></td><td><b>61 / 65</b></td></tr>
        </tbody>
      </table>
      <table>
        <thead>
          <tr>
            <th>E4b: Qwen2.5-VL-7B (20 GiB KV)</th>
            <th>OK/Err</th>
            <th>Active (Tot)</th>
            <th>HIGH p50/p95</th>
            <th>NORM p50</th>
            <th>GUI p50</th>
            <th>API p50</th>
            <th>RAG p50</th>
            <th>BATCH p50/p95</th>
            <th>Gate p95</th>
            <th>Reap/Slabs</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Direct <code>vLLM</code> (Stock FCFS)</td><td>88/88 (0)</td><td><b>52.8 s</b> (52.8)</td><td>32.5 / 33.5 s</td><td><b>4.8 s</b></td><td><b>3.0 s</b></td><td><b>0.77 s</b></td><td>7.2 s</td><td>29.2 / <b>34.1 s</b></td><td>0.0 s</td><td>0 / 0</td></tr>
          <tr class="hl"><td>CoPack Proxy (<code>copackd</code>)<sup>&ddagger;</sup></td><td>88/88 (0)</td><td>57.3 s (61.8)</td><td><b>1.05 / 1.32 s</b></td><td>8.3 s</td><td>17.4 s</td><td>35.1 s</td><td><b>7.2 s</b></td><td><b>24.5</b> / 37.9 s</td><td>35.4 s</td><td><b>128 / 7</b></td></tr>
        </tbody>
      </table>
      <div class="tbl-note">*E4a: 85.9% (37.64&nbsp;GiB) of <code>CoPack</code>&rsquo;s 43.81&nbsp;GiB logical spill reads hit Linux host page cache; logical KV read reduction vs. Stock is &minus;83.3%. <sup>&dagger;</sup>Static 50/50 ran unpaced with a 4&nbsp;GiB T1 (starving <code>BATCH</code> past 600&nbsp;s, biasing surviving <code>BATCH</code> p95); <code>CoPack</code> gate wait sat outside 600&nbsp;s socket timeout. <sup>&ddagger;</sup>E4b: standalone <code>copackd</code> (no <code>BudgetSHM</code>); 61.8&nbsp;s total includes 4.5&nbsp;s TTL sleep (57.3&nbsp;s net active, +8.6%); post-fix run paired with earlier <code>Direct vLLM</code> baseline.</div>
    </div>
    <div class="fig-box">{fig5}</div>
    <div class="caption"><b>Figure 5:</b> Experiment E4 generality across 32B and multimodal VLM workloads. (a) On <code>Qwen2.5-32B-FP8</code> (<i>N</i>&nbsp;=&nbsp;64, 32&nbsp;GiB pool), <code>CoPack</code> cuts logical KV reads &minus;83.3% (&minus;97.7%* <code>dm-2</code>) and <code>HIGH</code> p50 19.0&times; while trading +11.3% makespan and +6.3% User p95 vs. Stock. (b) On live multimodal <code>Qwen2.5-VL-7B</code> via <code>copackd</code>, <code>HIGH</code> improves 31.0&times;/25.4&times; while <code>GUI</code> (5.7&times;) and <code>API</code> (45.7&times;) p50 regress under <code>max_inflight=16</code> with 8 reserved <code>HIGH</code> slots.</div>
  </div>

  <h3>5.5 E5: Open-Loop Poisson Steady State (E5a) and <i>N</i>&nbsp;=&nbsp;512 Scaling (E5b)</h3>
  <p><b>E5a (Open-Loop Poisson, <i>N</i>&nbsp;=&nbsp;256 at 0.5&nbsp;agents/s, 32.0&nbsp;GiB pool):</b> E5a is our cleanest, confounder-free result: because <code>CoPack</code> incurred <b>0 evictions and 0 disk spills</b>, host page caching had zero impact. Across an 8.5-minute stream (1,162 turns storing ~50&nbsp;GiB cumulative KV), proactive reaping + compaction recycled 103 reaped slabs (25.75&nbsp;GiB, 6,031 chunks reaped), bounding active Tier-2 memory below <b>13.30&nbsp;GiB</b> (13,622&nbsp;MiB) with zero drift (Fig.&nbsp;6(a)). True physical NVMe writes dropped <b>&minus;94.5%</b> (51.14&rarr;2.83&nbsp;GiB) and reads <b>&minus;76.8%</b> (4.13&rarr;0.96&nbsp;GiB), while tightening <code>HIGH</code> p95 <b>2.3&times;</b> (7.37&rarr;3.22&nbsp;s) and <code>NORMAL</code> p95 <b>&minus;25.1%</b> (7.61&rarr;5.69&nbsp;s). Honest trade-offs: makespan +2.6% (735.9&rarr;755.3&nbsp;s), User p50/p95 1.21/7.67&rarr;1.25/8.80&nbsp;s (+14.7% p95), <code>BATCH</code> p95 4.72&times; worse (7.9&rarr;37.3&nbsp;s), <code>simple</code>/<code>medium</code> p95 8.3&rarr;26.0&nbsp;s / 7.4&rarr;16.0&nbsp;s, and freezes 0&rarr;38.</p>
  <p><b>E5b (<i>N</i>&nbsp;=&nbsp;512 Showdown, 48.0&nbsp;GiB pool, 2,352 turns, 66.33&nbsp;GiB nominal SB RAM):</b> <code>CoPack</code> executed 14 SB&rarr;KV and 7 KV&rarr;SB bidirectional shifts (stepping <code>vLLM</code> RSS down 45.7&rarr;42.6&nbsp;GiB in 0.5&nbsp;GiB increments mid-run at <i>t</i>=713&ndash;719&nbsp;s), served 526.2&nbsp;GiB from Tier-2 DRAM (76,969 hits, 0 lookup-to-load races, 73.2% vLLM offload hit rate matching Stock, 213 backpressure-dropped spills), reaped 13,509 chunks, and freed <b>189 reaped + 14 shrink-drained = 203 total slabs</b> (50.75&nbsp;GiB). Under heavy host memory pressure, spill traffic hit <code>dm-2</code> directly: logical KV reads fell <b>&minus;84.7%</b> (621.18&rarr;94.83&nbsp;GiB; physical <code>dm-2</code> &minus;82.7% from 634.7&rarr;109.8&nbsp;GiB), Engine TTFT p50/p95 fell 30.9&times;/12.4&times; (93.4/345.5&rarr;3.0/28.0&nbsp;s), and <code>HIGH</code> p50/p95 fell <b>53.5&times;/18.5&times;</b> (93.2/353.2&rarr;1.7/19.1&nbsp;s), leaving 0&nbsp;B on disk. Honest trade-offs &amp; confounder: completing all 2,352 turns spilled 98.60&nbsp;GiB logically and drove physical <code>dm-2</code> writes <b>+18.5% higher</b> than Stock&rsquo;s aborted run (141.6 vs. 119.6&nbsp;GiB); User TTFT p50/p95 regressed +5.9%/+2.2% (93.4/345.5&rarr;98.9/353.2&nbsp;s, <code>gate_wait</code> p50/p95 = 92.3/340.7&nbsp;s); <code>BATCH</code> p95 rose +35.2% (318.1&rarr;430.2&nbsp;s); freezes rose +33.2% (1,622&rarr;2,160); and GPU util fell 95.5%&rarr;88.0%. Moreover, although <code>CoPack</code> completed 512/512 (0 errors) vs. Stock&rsquo;s 15 timeouts (500/512; 3 verified agents timed out on their final turn) and unpaced Static 50/50&rsquo;s 109 timeouts (403/512), this comparison is <b>confounded by timeout placement</b> because <code>CoPack</code>&rsquo;s gate wait sat outside the 600&nbsp;s HTTP socket timeout.</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 4 (E5):</b> Open-loop Poisson steady state (E5a, <i>N</i>&nbsp;=&nbsp;256 at 0.5/s, 32&nbsp;GiB pool, 0 spills) and high-density <i>N</i>&nbsp;=&nbsp;512 matched 48.0&nbsp;GiB showdown (E5b, 2,352 turns).</div>
      <table>
        <thead>
          <tr>
            <th>Suite &amp; Condition</th>
            <th>OK/Err</th>
            <th>Makespan</th>
            <th>Eng p50/p95</th>
            <th>User p50/p95</th>
            <th>Gate p95</th>
            <th>HIGH p50/p95</th>
            <th>BATCH p95</th>
            <th>dm-2 R/W (Spill R/W)</th>
            <th>Shf</th>
            <th>Reap/Tot</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>E5a: Stock <code>vLLM</code> (16G/16G + <code>fs</code>)</td><td>256/256 (0)</td><td><b>735.9 s</b></td><td>1.21 / 7.67 s</td><td><b>1.21 / 7.67 s</b></td><td>0.0 s</td><td>1.28 / 7.37 s</td><td><b>7.9 s</b></td><td>4.13 / 51.14 G (<code>fs</code>: 4.09 R)</td><td>0/0</td><td>0 / 0</td></tr>
          <tr class="hl"><td>E5a: CoPack (Full, 32G)</td><td><b>256/256 (0)</b></td><td>755.3 s</td><td><b>1.05 / 4.46 s</b></td><td>1.25 / 8.80 s</td><td>6.2 s</td><td><b>0.97 / 3.22 s</b></td><td>37.3 s</td><td><b>0.96 / 2.83 G (0 / 0)</b></td><td>3/0</td><td><b>103 / 103</b></td></tr>
          <tr class="sep warn"><td>E5b: Stock <code>vLLM</code> (24G/24G + <code>fs</code>)</td><td>500/512<sup>&sect;</sup> (15)</td><td>1,356.7 s<sup>&ddagger;</sup></td><td>93.4 / 345.5 s</td><td>93.4 / 345.5 s</td><td>0.0 s</td><td>93.2 / 353.2 s</td><td><b>318.1 s</b></td><td>634.7 / <b>119.6 G</b> (<code>fs</code>: 621.2 R)</td><td>0/0</td><td>0 / 0</td></tr>
          <tr class="warn"><td>E5b: Static 50/50<sup>&dagger;</sup> (24G/4G+20G + <code>fs</code>)</td><td>403/512 (109)</td><td>1,243.8 s<sup>&ddagger;</sup></td><td>55.3 / 274.0 s</td><td>55.3 / 274.0 s</td><td>0.0 s</td><td>2.3 / <b>5.8 s</b></td><td>1.3 s<sup>&dagger;</sup></td><td>319.0 / 95.8 G (<code>fs</code>: 308.9 R)</td><td>0/0</td><td>0 / 0</td></tr>
          <tr class="hl"><td>E5b: CoPack (Full, 48G)<sup>&dagger;</sup></td><td><b>512/512 (0)</b></td><td>1,540.3 s</td><td><b>3.0 / 28.0 s</b></td><td>98.9 / 353.2 s</td><td>340.7 s</td><td><b>1.7</b> / 19.1 s</td><td>430.2 s</td><td><b>109.8</b> / 141.6 G (94.8 / 98.6)</td><td><b>14/7</b></td><td><b>189 / 203</b></td></tr>
        </tbody>
      </table>
      <div class="tbl-note"><sup>&ddagger;</sup>Aborted early by timeouts (2,288/2,352 turns for Stock; 1,863/2,352 for Static 50/50). <sup>&sect;</sup>Three Stock agents passed <code>VERIFY</code> before timing out on their final turn (500+15=515). <sup>&dagger;</sup>Confounder: Static 50/50 ran unpaced while <code>CoPack</code>&rsquo;s gate wait sat outside the 600&nbsp;s HTTP socket timeout (&sect;5.5, &sect;7).</div>
    </div>
    <div class="fig-box">{fig6}</div>
    <div class="caption"><b>Figure 6:</b> Experiment E5 open-loop Poisson steady state (E5a) and <i>N</i>&nbsp;=&nbsp;512 scaling (E5b). (a) Under 0.5&nbsp;agents/s arrivals, proactive reaping recycles 103 slabs (25.75&nbsp;GiB) to hold Tier-2 below 13.30&nbsp;GiB with 0 evictions, 0 spills (zero page-cache confounder), and &minus;94.5% physical NVMe writes, while trading 4.7&times; higher <code>BATCH</code> p95. (b) At <i>N</i>&nbsp;=&nbsp;512, <code>CoPack</code> cuts logical KV reads &minus;84.7% (&minus;82.7% <code>dm-2</code>) and <code>HIGH</code> p50 53.5&times;, with User p95 +2.2% and NVMe writes +18.5% (timeout-placement caveat in &sect;5.5).</div>
  </div>

  <h2>6. Lessons from Live Unified-Memory Stress Testing</h2>
  <p>Nine hours of live DGX Spark stress testing surfaced five generalizable systems lessons for any unified-memory LLM co-location stack:</p>
  <p class="lesson-box"><b>Lesson 1: Heterogeneous Cache Tiers Must Not Share One Eviction Policy (<i>Two-Tier Policy Inversion</i>).</b> Our initial E1 run stacked a 1.5&nbsp;GiB Tier-1 staging buffer running <code>auto_belady</code> above a 10.5&nbsp;GiB Tier-2 <code>ElasticSlabPool</code> also running <code>auto_belady</code> (same 24.0&nbsp;GiB pool). <code>Static 50/50</code> makespan exploded to 1,009.7&nbsp;s, Tier-2 traffic hit 596.2&nbsp;GiB, NVMe reads spiked to 262.4&nbsp;GiB, and warm KV speedup inverted to 0.52&times;. Telemetry exposed 142,223 Tier-1 evictions&mdash;<b>139,966 (98.4%)</b> of which were active <code>PHASE_THINKING</code> blocks (only 5 <code>ACTING</code>). Because <code>auto_belady</code> scores queued <code>THINKING</code> turns with high wait <i>W<sub>q</sub></i> as farther-in-future than short <code>ACTING</code> turns, Tier-1 evicted blocks <i>actively staging for prefill</i> to protect <code>ACTING</code> blocks <i>already durable in Tier-2 DRAM</i>. Specializing Tier-1 to <code>low_queue</code> (4.0&nbsp;GiB inside the same 24.0&nbsp;GiB pool) while keeping <code>auto_belady</code> on Tier-2 resolved it immediately: on apples-to-apples <code>Static 50/50</code> v1 vs. v2 (Fig.&nbsp;2(b)), Tier-1 evictions dropped <b>&minus;67.8%</b> (142.2k&rarr;45.8k), makespan <b>&minus;40.6%</b> (1,009.7&rarr;599.6&nbsp;s), Tier-2 reads <b>&minus;74.7%</b> (596.2&rarr;151.1&nbsp;GiB), and NVMe reads <b>&minus;53.4%</b> (262.4&rarr;122.4&nbsp;GiB); full <code>CoPack</code> reached 36.6k evictions and 585.3&nbsp;s. <i>Methodological caveat:</i> v1&rarr;v2 changed both Tier-1 size (1.5&rarr;4.0&nbsp;GiB) and policy simultaneously, and under capacity pressure <code>low_queue</code> at 4.0&nbsp;GiB still saw 80.9% <code>THINKING</code> evictions in E1 Static (37,029/45,780) and 99.8% in E4a 32B (93,986/94,186); a fixed-size 1-factor control is needed to separate sizing vs. policy shares. The principle applies across all multi-tier KV stores (<code>vLLM</code> Tiering, <code>LMCache</code> [6], <code>Mooncake</code> [5], <code>CachedAttention</code> [4]): transient staging gateways must protect imminent transfers while retention tiers optimize long-horizon reuse.</p>
  <p class="lesson-box"><b>Lesson 2: Unified Memory Eliminates PCIe Copies, Not Engine-Internal DRAM Copies (<i>The Tier-1&harr;Tier-2 Copy Tax</i>).</b> Across every single-wave Stock comparison, <code>CoPack</code> slashed logical KV disk reads 83.3%&ndash;84.9% (82.7%&ndash;97.7% physical <code>dm-2</code>) yet ran 6.5% slower in E1 (213.9&nbsp;GiB T2 reads; GPU util 94.7%&rarr;91.6%), 11.3% slower in E4a 32B (2.80&nbsp;TiB T2 reads; 95.9%&rarr;89.1%), and at lower GPU util in E5b (526.2&nbsp;GiB T2 reads; 95.5%&rarr;88.0%). Because out-of-tree elasticity in stock <code>vLLM 0.35.0</code> must sit behind a pinned Tier-1 staging buffer, every store/promote pays CPU&harr;CPU <code>memcpy</code> and lock overhead that exceeds uncontended local NVMe latency despite Stock reading 6.0&times;&ndash;6.6&times; more logical KV disk bytes (12.7&times;&ndash;42.6&times; physical <code>dm-2</code> on E1/E4a). <b>Recommendation for engine authors (<code>vLLM</code> [2], <code>SGLang</code> [3]):</b> make the <i>primary Tier-1 CPU KV allocator</i> natively <code>mmap</code>/<code>munmap</code> slab-elastic to capture both zero-copy performance and cross-boundary elasticity.</p>
  <p class="lesson-box"><b>Lesson 3: Linux <code>cgroup v2</code> <code>memory.current</code> Overcounts Dead Clean Page Cache (<i>The <code>inactive_file</code> Ghost-Memory Illusion</i>).</b> Across E1&ndash;E5, at run end with strictly <b>0.0&nbsp;MiB</b> live sandbox <code>anon</code> memory (<code>sb_effective_end</code> = 0.0&ndash;4.7&nbsp;MiB), raw <code>memory.current</code> still reported <b>934&ndash;2,719&nbsp;MiB</b> of dead clean <code>inactive_file</code> page cache (1,988&nbsp;MiB E1 Stock, 2,719&nbsp;MiB E1 thrash, 2,192&nbsp;MiB E5b <code>CoPack</code>, 1,102&nbsp;MiB E4a <code>CoPack</code>, 934&nbsp;MiB E1 <code>CoPack</code>). Naive controllers reading <code>memory.current</code> hallucinate 1&ndash;3&nbsp;GiB of phantom sandbox occupancy; cgroup v2 orchestrators must control on Eq.&nbsp;(2) and issue Linux 6.1+ <code>memory.reclaim</code> [16] before tightening <code>memory.max</code>.</p>
  <p class="lesson-box"><b>Lesson 4: Control-Plane Signals Must Match the Actuated Resource Domain (<i>GPU HBM vs. Host DRAM Decoupling</i>).</b> Under dense fleets, GPU KV occupancy stays pegged at <b>99.9%&ndash;100.0%</b> across E1, E2, E4a, E5a, and E5b by design. Triggering host-DRAM SB&rarr;KV transfers from GPU HBM occupancy steals sandbox RAM without relieving GPU HBM, and coupling <code>drain_urgent</code> to benign admission bursts needlessly drops <code>SHARED</code>/<code>HIGH</code> KV blocks. <b>Rule:</b> Tier-2 fill/evicts actuate host-DRAM elasticity; GPU KV/queue depth actuate admission pacing; reserve <code>drain_urgent</code> strictly for physical PSI or OOM emergencies.</p>
  <p class="lesson-box"><b>Lesson 5: Admission Pacing Is a Memory-Safety Primitive with an Explicit Fairness&ndash;Endurance Pareto Frontier.</b> In E2 (R3&rarr;R4&rarr;R5), concurrency pacing bounded peak active Tier-2 KV to 12.24&nbsp;GiB (R4), hitting 0 evictions and 0 spills (5.1&nbsp;GiB <code>dm-2</code> writes, &minus;88.0% vs. Stock) at the cost of 313.3&nbsp;s <code>BATCH</code> p95. Smooth WFQ wait-credit aging (R5, Eq.&nbsp;(3)) eliminates discontinuous timeout-cliff priority inversion, cutting <code>BATCH</code> p95 &minus;64.3% (111.7&nbsp;s) and reaching the fastest makespan (585.3&nbsp;s) while trading 0&rarr;2,252 exclusive spills&mdash;exposing <code>batch_max_wait_s</code> as an explicit SSD-endurance vs. tail-SLA knob (while requiring careful <code>HIGH</code> slot sizing to avoid starving cold <code>NORMAL</code> traffic as in E4b).</p>

  <h2>7. Limitations, Threats to Validity, and Related Work</h2>
  <p><b>Threats to Validity &amp; Follow-Up Work:</b> (1) <i>Buffered Spill Page-Cache Confounder:</i> Uncapped Docker + buffered POSIX spill files let Linux host page cache absorb 85.9% of E4a, &gt;92% of E3, and ~67% of E1 spill reads (E2-R4 and E5a had 0 spills = zero confounder); hardened <code>v0.0.2</code> enables <code>POSIX_FADV_DONTNEED</code> by default, pending container-capped re-runs. (2) <i>Timeout Placement, Unpaced Static 50/50, &amp; Missing <code>Stock + Pacing</code>:</i> Placing <code>pacing_gate.acquire()</code> outside the 600&nbsp;s HTTP timeout gave paced <code>CoPack</code> extra deadline headroom vs. unpaced baselines in E4a/E5b, and without <code>Stock vLLM + Pacing</code>, <code>HIGH</code> QoS gains (12&times;&ndash;53.5&times;) stem primarily from admission pacing rather than elastic slabs; follow-up runs must enforce unified end-to-end deadlines (<code>gate_wait + engine_ttft &le; 600&nbsp;s</code>) and add <code>Stock + Pacing</code>, <code>LMCache</code>, and <code>SGLang HiCache</code>. (3) <i>Harness, Splicing, &amp; Workload Scope:</i> E3 had an engine-only TTFT logging bug (now fixed), a 9&nbsp;s Wave-2 burst (5.23&nbsp;GiB peak), and no Stock baseline; E4b spliced a post-fix verification run with an earlier baseline and ran <code>copackd</code> standalone; E2 reused R0/R5 from E1; Lesson&nbsp;1 changed Tier-1 size and policy together; our coding harness discards generated LLM tokens rather than running autonomous edits; and all runs used single-seed <code>seed=42</code> (~9&nbsp;h live Spark runtime). (4) <i>Platform &amp; TP=1 Scope:</i> All live runs used one Linux DGX Spark with <code>vLLM 0.35.0</code>; TP&gt;1 is rejected fail-fast, and SGLang, llama.cpp, macOS <code>PortablePosixDriver</code>, Strix Halo, and Apple Silicon remain unit-tested only.</p>
  <p><b>Related Work:</b> PagedAttention [2], SGLang RadixAttention [3], CachedAttention [4], Mooncake [5], LMCache [6], and <code>llama.cpp</code> [17] advance KV prefix caching and disaggregated transfer assuming static host memory budgets per node. Firecracker [7] and REAP [8] pack serverless sandboxes independently of LLM KV management. Our Paper&nbsp;1 (<code>CoPack-Agents v0.0.1</code> [1]) bridged zero-swap Firecracker reclamation and phase-aware eviction but left host KV static; <code>v0.0.2</code> removes that static boundary at the physical OS layer via <code>mmap</code>/<code>munmap</code> slabs, shrink-before-grow <code>cgroup v2</code> conservation, tier-specialized eviction, proactive reaping with exclusive spill, and smooth-WFQ admission pacing.</p>

  <h2>8. Conclusion</h2>
  <p>Static host-RAM boundaries cannot simultaneously serve dense KV working sets and bursty agent sandboxes on unified-memory workstations. On live NVIDIA DGX Spark hardware, <code>CoPack</code> (<code>CoPack-Agents v0.0.2</code>) demonstrates strict cross-boundary physical memory conservation (0 violations across 11 traces, 0 OOM kills), bidirectional 3.0&nbsp;&harr;&nbsp;17.0&nbsp;GiB <code>mmap</code>/<code>munmap</code>&nbsp;&harr;&nbsp;<code>cgroup v2</code> breathing, confounder-free zero-spill steady-state operation (E5a: &minus;94.5% physical NVMe writes, 0 evictions, 103 slabs recycled with zero drift), and 83.3%&ndash;90.8% logical KV disk-read reductions across 7B and 32B models. Equally important, our transparent evaluation exposes the exact remaining obstacles&mdash;the Tier-1&harr;Tier-2 DRAM copy tax (+6.5%&ndash;11.3% makespan), buffered spill page caching, and timeout/pacing confounders&mdash;providing a concrete blueprint for native slab-elastic primary KV allocators in future unified-memory inference engines. Code, tests, figures, and raw traces: <code>github.com/abhipatnala/copack-agents</code>.</p>

  <h2>References</h2>
  <ol class="refs">
    <li>A. Patnala. CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents. <i>arXiv:2612.35695</i>, 2026.</li>
    <li>W. Kwon et al. Efficient Memory Management for Large Language Model Serving with PagedAttention. <i>SOSP &rsquo;23</i>, pp. 611&ndash;626, 2023.</li>
    <li>L. Zheng et al. SGLang: Efficient Execution of Structured Language Model Programs. <i>NeurIPS &rsquo;24</i>, 2024.</li>
    <li>B. Gao et al. Cost-Efficient Large Language Model Serving for Multi-Turn Conversations with CachedAttention. <i>USENIX ATC &rsquo;24</i>, pp. 111&ndash;126, 2024.</li>
    <li>R. Qin et al. Mooncake: A KVCache-Centric Disaggregated Architecture for LLM Serving. <i>USENIX FAST &rsquo;25</i>, 2025.</li>
    <li>Y. Cheng et al. LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference. Open-Source System, 2025.</li>
    <li>A. Agache et al. Firecracker: Lightweight Virtualization for Serverless Applications. <i>USENIX NSDI &rsquo;20</i>, pp. 419&ndash;434, 2020.</li>
    <li>D. Ustiugov et al. Benchmarking, Analysis, and Optimization of Serverless Function Snapshots. <i>ASPLOS &rsquo;21</i>, pp. 559&ndash;572, 2021.</li>
    <li>L. A. B&eacute;l&aacute;dy. A Study of Replacement Algorithms for a Virtual-Storage Computer. <i>IBM Systems Journal</i>, 5(2):78&ndash;101, 1966.</li>
    <li>A. Demers, S. Keshav, and S. Shenker. Analysis and Simulation of a Fair Queueing Algorithm. <i>ACM SIGCOMM</i>, pp. 1&ndash;12, 1989.</li>
    <li>A. K. Parekh and R. G. Gallager. A Generalized Processor Sharing Approach to Flow Control in Integrated Services Networks: The Single-Node Case. <i>IEEE/ACM Trans. Networking</i>, 1(3):344&ndash;357, 1993.</li>
    <li>L. S. Brakmo and L. L. Peterson. TCP Vegas: End to End Congestion Avoidance on a Global Internet. <i>IEEE JSAC</i>, 13(8):1465&ndash;1480, 1995.</li>
    <li>B. Hui et al. Qwen2.5-Coder Technical Report. <i>arXiv:2409.12186</i>, 2024.</li>
    <li>Qwen Team. Qwen2.5 Technical Report. <i>arXiv:2412.15115</i>, 2024.</li>
    <li>S. Bai et al. Qwen2.5-VL Technical Report. <i>arXiv:2502.13923</i>, 2025.</li>
    <li>T. Heo and J. Weiner. Control Group v2 and Pressure Stall Information (PSI). <i>Linux Kernel Documentation</i>, 2024.</li>
    <li>G. Gerganov and llama.cpp Contributors. llama.cpp: LLM Inference in C/C++. Open-Source Software, 2024.</li>
  </ol>

</div>
</body>
</html>
"""


def main() -> int:
    chrome = _find_chrome()
    print(f"Using Chrome: {chrome}")
    convert_svg_figures_to_pdf(chrome)
    html = build_paper_html()
    out_pdf = PAPER_DIR / "main.pdf"
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "paper2.html"
        hp.write_text(html, encoding="utf-8")
        _chrome_print(chrome, hp, out_pdf)
    print(f"Built {out_pdf} ({out_pdf.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
