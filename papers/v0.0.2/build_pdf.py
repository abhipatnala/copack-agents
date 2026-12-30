#!/usr/bin/env python3
"""Compile vector PDF figures (for pdflatex/Overleaf/arXiv) and two-column papers/v0.0.2/main.pdf.

Uses local Google Chrome headless printing to produce crisp vector PDFs with zero
LaTeX installation required, while keeping papers/v0.0.2/main.tex + papers/v0.0.2/figures/*.pdf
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
    raise SystemExit("Google Chrome / Chromium not found; compile papers/v0.0.2/main.tex via pdflatex.")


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


def _inject_wbr(html: str) -> str:
    """Insert invisible <wbr> break points in long code spans and URLs outside SVG/CSS.

    Prevents Chromium's greedy 2-column justifier from creating stretched whitespace
    rivers before long identifiers (e.g., ElasticRAMSlabTierManager, POSIX_FADV_DONTNEED)
    or repository URLs, while keeping short code tokens unbroken.
    """
    def _break_code(m: re.Match[str]) -> str:
        inner = m.group(1)
        # Skip ones containing nested HTML tags
        if "<" in inner:
            return m.group(0)
        s = inner
        # Keep leading CLI flag double-dash glued to the first word so `--` never orphans at EOL
        s = re.sub(r"(^|\s)--(?=[A-Za-z0-9])", r"\1&#8209;&#8209;", s)
        if len(inner) >= 11:
            # Break after _, /, :, =, .
            s = re.sub(r"([_/:=.])(?=[A-Za-z0-9])", r"\1<wbr>", s)
            # Break after internal hyphen (not leading --)
            s = re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", "-<wbr>", s)
        return f"<code>{s}</code>"

    def _break_link(m: re.Match[str]) -> str:
        prefix, text = m.group(1), m.group(2)
        if len(text) < 18 or "<" in text:
            return m.group(0)
        s = re.sub(r"([/])(?=[A-Za-z0-9])", r"\1<wbr>", text)
        return f"{prefix}{s}</a>"

    parts = re.split(r"(<svg\b.*?</svg>|<style\b.*?</style>)", html, flags=re.DOTALL)
    for i in range(0, len(parts), 2):
        chunk = parts[i]
        chunk = re.sub(r"<code>([^<]+)</code>", _break_code, chunk)
        chunk = re.sub(r"(<a\b[^>]*>)([^<]+)</a>", _break_link, chunk)
        parts[i] = chunk
    return "".join(parts)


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
    fig_e6 = _embed_svg("fig7_e6_60s_density_sweep.svg")
    fig_e3 = _embed_svg("fig4_e3_bidirectional_trace.svg")
    fig_e1 = _embed_svg("fig2_e1_matched_and_inversion.svg")
    fig_e2 = _embed_svg("fig3_e2_ablation_ladder.svg")
    fig_e5 = _embed_svg("fig6_e5_poisson_and_n512.svg")
    fig_e4 = _embed_svg("fig5_e4_32b_and_vlm.svg")

    return f"""<!doctype html>
<html lang="en-US">
<head>
<meta charset="utf-8">
<title>Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets</title>
<style>
  @page {{
    size: letter;
    margin: 0.48in 0.52in 0.50in 0.52in;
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
    -webkit-hyphens: auto;
    hyphenate-limit-chars: 6 3 2;
    text-wrap: pretty;
  }}
  a {{
    color: #1D4ED8;
    text-decoration: none;
    hyphens: none;
    -webkit-hyphens: none;
  }}
  .title-block {{
    text-align: center;
    margin-bottom: 10pt;
    padding-bottom: 6pt;
    border-bottom: 0.75pt solid #CBD5E1;
  }}
  .title-block h1 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 13.5pt;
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
    font-size: 8.5pt;
    color: #475569;
    margin: 2.5pt 0 0 0;
  }}
  .columns {{
    column-count: 2;
    column-gap: 0.26in;
  }}
  .abstract {{
    margin: 0 0 8pt 0;
    padding: 0 0 6pt 0;
    border-bottom: 0.6pt solid #E2E8F0;
    font-size: 8.4pt;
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
    font-size: 9.9pt;
    font-weight: 700;
    color: #0F172A;
    margin: 8.5pt 0 3.5pt 0;
    text-align: left;
    hyphens: none;
    -webkit-hyphens: none;
    break-after: avoid;
  }}
  h3 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 8.85pt;
    font-weight: 700;
    color: #1E293B;
    margin: 6.5pt 0 2.4pt 0;
    text-align: left;
    hyphens: none;
    -webkit-hyphens: none;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 4.8pt 0;
  }}
  .takeaway {{
    background: #F8FAFC;
    border-left: 2.4pt solid #0D9488;
    padding: 3.5pt 6pt;
    margin: 2pt 0 5pt 0;
    font-size: 8.4pt;
    line-height: 1.24;
    text-align: left;
    hyphens: none;
    -webkit-hyphens: none;
    break-inside: avoid;
  }}
  ul, ol {{
    margin: 1.5pt 0 4.8pt 0;
    padding-left: 13.5pt;
  }}
  li {{
    margin-bottom: 2.2pt;
  }}
  code {{
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 7.4pt;
    color: #0F172A;
    hyphens: none;
    -webkit-hyphens: none;
  }}
  .eq-block {{
    margin: 5pt 0;
    padding: 3.5pt 5pt;
    font-family: "Times New Roman", Times, serif;
    font-size: 8.45pt;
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
    width: 93% !important;
    margin: 0 auto;
  }}
  .caption {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 7.7pt;
    line-height: 1.26;
    color: #334155;
    margin-top: 3.5pt;
    text-align: left;
    hyphens: none;
    -webkit-hyphens: none;
  }}
  .caption b {{ color: #0F172A; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 7.1pt;
    margin: 2.5pt 0 4pt 0;
    break-inside: avoid;
  }}
  table.lessons-tbl {{
    font-size: 7.15pt;
  }}
  table.lessons-tbl th, table.lessons-tbl td {{
    text-align: left;
    white-space: normal;
    vertical-align: top;
    padding: 3.0pt 4.5pt;
    hyphens: none;
    -webkit-hyphens: none;
  }}
  .tbl-wrap {{
    margin: 5pt 0 6.5pt 0;
    break-inside: avoid;
  }}
  .tbl-cap {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 7.8pt;
    color: #1E293B;
    margin-bottom: 2.8pt;
    text-align: left;
    hyphens: none;
    -webkit-hyphens: none;
  }}
  th {{
    text-align: right;
    padding: 2.6pt 3.5pt;
    border-top: 1.2pt solid #0F172A;
    border-bottom: 0.75pt solid #475569;
    font-weight: 700;
    color: #0F172A;
    white-space: nowrap;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  td {{
    text-align: right;
    padding: 2.3pt 3.5pt;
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
  tr.subhdr td {{
    background: #F8FAFC;
    font-weight: 700;
    color: #0F172A;
    border-top: 0.85pt solid #64748B;
    border-bottom: 0.6pt solid #94A3B8;
  }}
  tr.sep td {{
    border-top: 0.8pt solid #94A3B8;
  }}
  table tbody tr:last-child td {{
    border-bottom: 1.2pt solid #0F172A;
  }}
  .tbl-note {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 6.75pt;
    line-height: 1.25;
    color: #475569;
    margin-top: 2pt;
    text-align: left;
    hyphens: none;
    -webkit-hyphens: none;
  }}
  .lesson-box {{
    margin: 0 0 4.6pt 0;
  }}
  .refs {{
    font-size: 7.1pt;
    line-height: 1.18;
    padding-left: 14pt;
    margin-top: 2pt;
    text-align: left;
    hyphens: none;
    -webkit-hyphens: none;
  }}
  .refs li {{
    margin-bottom: 1.1pt;
  }}
</style>
</head>
<body>

<div class="title-block">
  <h1>Elastic Unified-Memory Co-Packing: Bidirectional KV&ndash;Sandbox Slab Swapping<br>and Lifecycle-Aware Admission for Local AI Agent Fleets</h1>
  <p class="author">Avinash Patnala &nbsp;&middot;&nbsp; Sai Srinivas Somarouthu &nbsp;&middot;&nbsp; Reetu Singh</p>
  <p class="affil">Independent Researchers &nbsp;&middot;&nbsp; <a href="https://github.com/abhipatnala/copack-agents">github.com/abhipatnala/copack-agents</a></p>
</div>

<div class="columns">

  <div class="abstract">
    <div class="abstract-title">Abstract</div>
    Single-node unified-memory workstations such as NVIDIA DGX Spark (121&nbsp;GiB) eliminate the PCIe transfer wall between CPU and GPU, making it practical to co-locate an open-weights LLM alongside dozens or hundreds of stateful AI agent sandboxes on one host. Yet stock inference engines still carve host DRAM into a rigid, startup-pinned KV cache pool disconnected from co-located sandboxes. In our prior work (<code>CoPack-Agents v0.0.1</code> [1]), this static boundary caused KV hit rates to collapse from 70.1% to 28.7% at <i>N</i>=96 agents even while sandbox RAM sat idle.<br><br>
    We present <code>CoPack</code> (<code>v0.0.2</code>), an elastic memory and admission-control layer for single-node Linux unified-memory hosts (TP=1) requiring no kernel patches or core <code>vLLM</code> forks. <code>CoPack</code> replaces static host-RAM partitioning with four coordinated mechanisms: (1)&nbsp;an OS <code>mmap</code>/<code>munmap</code> elastic KV slab pool paired with a two-phase shrink-before-grow protocol that shifts physical DRAM bidirectionally between KV cache and zero-swap sandbox cgroups; (2)&nbsp;proactive reaping of finished agents&rsquo; KV blocks, lock-free slab compaction, and write-on-evict exclusive disk spilling that bypasses host page cache to eliminate write-through SSD wear; (3)&nbsp;tier-specialized eviction that protects imminent prefills in the Tier-1 staging buffer while retaining tool-blocked contexts in Tier-2; and (4)&nbsp;an OpenAI-compatible proxy (<code>copackd</code>) defaulting to unpaced native-priority pass-through, with opt-in fair-queueing and engine-agnostic auto-pacing for non-priority or heavily overcommitted fleets.<br><br>
    We evaluate <code>CoPack</code> on a live NVIDIA DGX Spark (GB10, zero swap) running <code>vLLM 0.35.0</code> across six matched-memory workloads spanning 7B FP8, 32B FP8, and multimodal VLM fleets. Physical memory conservation holds with 0 violations and 0 OOM kills across all 16 elastic traces. In a zero-confounder six-way 60&nbsp;s real-SLO density sweep (with OS page-cache bypass and a unified end-to-end deadline), <b>unpaced Elastic RAM + native <code>vLLM</code> priority</b> doubles zero-error closed-wave density (32&rarr;64 agents), cuts <code>HIGH</code> p95 11.2&times; at <i>N</i>=64 (24.2&rarr;2.16&nbsp;s), is the <i>only</i> configuration meeting both 15&nbsp;s User (9.61&nbsp;s) and 5&nbsp;s <code>HIGH</code> (2.63&nbsp;s) SLOs under overloaded Poisson arrivals (&lambda;=1.0/s), and cuts unmasked physical NVMe writes by <b>85.1%&ndash;94.7%</b>. Across our broader evaluation, <code>CoPack</code> breathes bidirectionally across 3.0&harr;17.0&nbsp;GiB in 4.2&nbsp;s, cuts logical KV disk reads 83.3%&ndash;90.8% on 7B and 32B models, and transparently quantifies its remaining trade-offs: a +6.5%&ndash;11.3% Tier-1&harr;Tier-2 DRAM copy tax and black-box <i>C</i><sub>sat</sub> underestimation under opt-in auto-pacing. Code, tests, and raw datasets are publicly available at <a href="https://github.com/abhipatnala/copack-agents">github.com/abhipatnala/copack-agents</a>.
  </div>

  <h2>1. Introduction</h2>
  <p>Local deployment of multi-agent AI fleets&mdash;combining coding workers, GUI automation agents, RAG analysts, stateless monitors, and latency-sensitive alerts&mdash;is moving onto high-memory unified-memory workstations such as NVIDIA DGX Spark (121&nbsp;GiB). On these single-node systems (TP=1), CPU and GPU share one physical DRAM pool, enabling a single operator to run a 7B&ndash;32B or multimodal model alongside dozens or hundreds of isolated agent sandboxes.</p>
  <p>In our prior work (<code>CoPack-Agents v0.0.1</code> [1]), we eliminated swap-induced kernel exhaustion via zero-swap dirty-page freezing and introduced phase-aware KV eviction (<code>auto_belady</code>) plus Virtual Finish Time (VFT) scheduling inside <code>vLLM 0.35.0</code> [2]. Yet that study hit an architectural wall: stock <code>vLLM</code> pins a fixed CPU KV buffer (<code>cpu_bytes_to_use</code>) at startup. Once a fleet&rsquo;s live KV working set outgrew that ceiling at <i>N</i>&nbsp;=&nbsp;96, KV hit rates collapsed from 70.1% to 28.7% even while gigabytes of host DRAM sat idle in the sandbox cgroup&mdash;and conversely, KV-heavy static splits starved concurrent sandbox bursts.</p>
  <p>Removing that static boundary on live unified-memory hardware requires solving four coupled systems challenges:</p>
  <ol>
    <li><b>Physical reclamation vs. logical accounting:</b> Standard allocators rarely return freed arenas to Linux. Shifting physical RAM from KV cache to a zero-swap sandbox cgroup without OOM kills demands slab-granular <code>mmap</code>/<code>munmap</code> reclamation, a shrink-before-grow handshake, and clean-page-cache-aware working-set accounting.</li>
    <li><b>Multi-tier eviction pathology:</b> Applying phase-aware eviction identically across a small Tier-1 DMA gateway and a larger Tier-2 DRAM pool triggers destructive re-promotion thrashing unless eviction roles are specialized by tier.</li>
    <li><b>Write-through SSD amplification and dead KV zombies:</b> Stock <code>vLLM</code>&rsquo;s <code>fs</code> tier mirrors every offloaded block to NVMe even when DRAM satisfies hits, while exited agents&rsquo; KV blocks remain resident until overwritten by LRU pressure.</li>
    <li><b>Pacing trade-offs across SLO regimes:</b> External concurrency gates prevent GPU preemption storms at extreme overcommit (<i>N</i>=256&ndash;512), yet naive gating adds queueing delay that degrades tight real-time (&le;60&nbsp;s) SLOs on engines with native priority scheduling.</li>
  </ol>
  <p>This paper presents <code>CoPack</code> (<code>v0.0.2</code>), a zero-dependency Python systems layer for single-node Linux unified-memory hosts (TP=1). We make four contributions: (1)&nbsp;cross-boundary physical memory conservation via OS <code>mmap</code>/<code>munmap</code> KV slabs, <code>BudgetSHM</code>&nbsp;v2, and clean-cache-stripped <code>cgroup v2</code> telemetry (&sect;3.1); (2)&nbsp;tier-specialized eviction, proactive <code>PHASE_CLOSED</code> reaping, write-on-evict <code>ExclusiveDiskSpillStore</code> (<code>POSIX_FADV_DONTNEED</code>), and <code>copackd</code> defaulting to unpaced pass-through (<code>--max-inflight 0</code>) with opt-in static WFQ and engine-agnostic auto-pacing (&sect;3.2&ndash;3.3); (3)&nbsp;a live DGX Spark evaluation answering five research questions across 7B, 32B, and multimodal VLM fleets, anchored by a zero-confounder six-way 60&nbsp;s real-SLO density sweep (&sect;4&ndash;5); and (4)&nbsp;four generalizable systems lessons for unified-memory LLM serving (&sect;6). All code, tests, figure scripts, and raw CSV/trace artifacts are publicly available at <a href="https://github.com/abhipatnala/copack-agents">github.com/abhipatnala/copack-agents</a>.</p>

  <h2>2. Motivation: Why Static Co-Location Fails</h2>
  <p>Static partitioning forces an impossible compromise on unified-memory hosts. Consider budgeting 24.0&nbsp;GiB of host DRAM (outside model weights and GPU KV) for sandboxes and offloaded KV cache. Under a dense <i>N</i>=192 coding fleet (E1), a sandbox-heavy split (16G SB / 8G KV) avoids sandbox freezes but drives 233&nbsp;GiB of NVMe KV reads; a KV-heavy split (6G SB / 18G KV) suffers 588 freezes and the slowest makespan; and a 50/50 split still reads 122&nbsp;GiB from SSD at <i>N</i>=192 while stranding nearly half of sandbox DRAM on 32B workloads where KV dominates (E4a). Worse, agent fleets alternate between long-context reasoning waves and sudden multi-gigabyte build/test bursts; no static ratio fits both.</p>
  <p>Even within an elastic pool, three secondary pathologies erode endurance and latency: (1)&nbsp;stock <code>vLLM</code>&rsquo;s inclusive <code>fs</code> tier mirrors every offloaded block to SSD even when DRAM serves most hits; (2)&nbsp;finished agents leave zombie KV blocks pinned in DRAM until LRU evicts them; and (3)&nbsp;external admission gates must balance preemption safety under extreme overcommit (<i>N</i>=512) against continuous-batching latency under tight (&le;60&nbsp;s) SLOs.</p>

  <div class="span-all">
    <div class="fig-box">{fig1}</div>
    <div class="caption"><b>Figure 1:</b> Architecture of <code>CoPack</code> (<code>v0.0.2</code>) on single-node unified-memory Linux hardware (TP=1). <code>copackd</code> defaults to unpaced native-priority pass-through (<code>--max-inflight 0</code>) with opt-in smooth-WFQ or engine-agnostic auto-pacing. <code>ElasticMemoryOrchestrator</code> enforces strict physical conservation (<i>M</i><sub>sb</sub>(<i>t</i>)+<i>M</i><sub>T1</sub>+<i>M</i><sub>T2,alloc</sub>(<i>t</i>)&le;<i>M</i><sub>total</sub>) via shrink-before-grow handshakes over <code>BudgetSHM</code>&nbsp;v2, while <code>vLLM</code> runs tier-specialized eviction (<code>low_queue</code> on Tier-1, <code>auto_belady</code> + proactive reap + exclusive disk spill on Tier-2).</div>
  </div>

  <h2>3. Design of CoPack (<code>v0.0.2</code>)</h2>
  <p>Figure&nbsp;1 illustrates <code>CoPack</code>&rsquo;s architecture. All components use pure Python stdlib with zero external runtime dependencies and target single-node TP=1 hosts (TP&gt;1 sharding is rejected fail-fast across three layers).</p>

  <h3>3.1 Elastic <code>mmap</code>/<code>munmap</code> Slabs and Physical Conservation</h3>
  <p>Our Tier-2 manager (<code>ElasticRAMSlabTierManager</code>) implements <code>vLLM 0.35.0</code>&rsquo;s <code>SecondaryTierManager</code> interface atop an elastic slab pool (<code>ElasticSlabPool</code>), allocating anonymous OS <code>mmap</code> slabs aligned to each model&rsquo;s exact 256-token KV chunk geometry (256&nbsp;MiB slabs for 7B FP8 / VLM BF16 at 98.4% packing; 512&nbsp;MiB slabs for 32B FP8 at 100% packing), avoiding the 37.5% waste naive slabs incur on 32B&ndash;70B models. Calling <code>mm.close()</code> invokes kernel <code>munmap()</code>, immediately dropping <code>vLLM</code>&rsquo;s OS <code>VmRSS</code>.</p>
  <p><b>Per-Slot Pinning and Rollback:</b> Concurrent I/O threads synchronize via per-slot pins (<code>slot_pins</code>), duplicate-put deduplication, and a slab <code>draining</code> gate. Before unmapping a victim slab, the pool waits for active DMA copies, evacuates high-value survivors into non-draining slabs (or spills under urgent pressure), and calls <code>munmap()</code>. Because draining pinned slabs under saturated 32B/<i>N</i>=512 load takes 0.2&ndash;2.25&nbsp;s, the orchestrator enforces bounded timeouts and rolls back cleanly without risking OOMs.</p>
  <p><b>Shrink-Before-Grow (<code>BudgetSHM</code>&nbsp;v2):</b> The orchestrator and engine coordinate via a 256-byte shared-memory block split into two isolated 128-byte seqlock cache lines: Line&nbsp;0 (Coordinator&rarr;KV: target bytes, urgent flags, sequence number) and Line&nbsp;1 (KV&rarr;Coordinator: acknowledged and physically allocated slab bytes, live hit/eviction counters, drain latency, and single-rank <code>kv_pid</code>). Every resize enforces strict physical conservation:</p>

  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body"><i>M</i><sub>sb</sub>(<i>t</i>) &nbsp;+&nbsp; <i>M</i><sub>T1</sub> &nbsp;+&nbsp; <i>M</i><sub>T2,alloc</sub>(<i>t</i>) &nbsp;&le;&nbsp; <i>M</i><sub>total</sub> &emsp; &forall;<i>t</i></div>
      <div class="eq-num">(1)</div>
    </div>
  </div>

  <p>For SB&rarr;KV transfers, <code>CoPack</code> freezes <code>IDLE</code> sandboxes, invokes Linux 6.1+ <code>memory.reclaim</code>, and verifies the tightened <code>memory.max</code> before raising <code>target_kv_bytes</code>. For KV&rarr;SB transfers, it lowers <code>target_kv_bytes</code> and waits until <code>BudgetSHM</code> confirms <i>physical</i> <code>allocated_kv_bytes</code> &le; target (post-<code>munmap</code>) before raising <code>memory.max</code>. Proportional multi-slab steps (&Delta; &isin; [1, <code>max_step_slabs</code>]) respond rapidly to admission bursts or Linux PSI [16] spikes.</p>
  <p><b>Working-Set Accounting:</b> Because raw <code>cgroup v2</code> <code>memory.current</code> retains gigabytes of dead clean page cache from exited sandboxes (&sect;6), <code>CgroupV2Controller</code> controls on non-reclaimable working memory from <code>memory.stat</code>:</p>

  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body"><i>M</i><sub>eff</sub> &nbsp;=&nbsp; max(&thinsp;<code>anon</code> + <code>shmem</code>,&nbsp; max(0,&nbsp; <code>memory.current</code> &minus; <code>inactive_file</code> &minus; <code>slab_reclaimable</code>)&thinsp;)</div>
      <div class="eq-num">(2)</div>
    </div>
  </div>

  <p>while decoupling Tier-2 DRAM expansion from GPU HBM occupancy whenever a live Tier-2 peer is attached.</p>

  <h3>3.2 Tier-Specialized Eviction, Reaping, and Exclusive Spill</h3>
  <p><b>Tier-Specialized Eviction:</b> Tier-1 is a transient DMA gateway that must protect imminent <code>PHASE_THINKING</code> prefills, whereas Tier-2 is a multi-gigabyte retention pool preserving <code>PHASE_ACTING</code> contexts across turns. <code>CoPack</code> assigns <code>low_queue</code> on Tier-1 and <code>auto_belady</code> [9] on Tier-2 (auto-selected when elastic Tier-2 is active), preventing <i>Two-Tier Policy Inversion</i> (&sect;6).</p>
  <p><b>Proactive Reaping and Compaction:</b> An <i>O</i>(<i>k</i><sub>agent</sub>) inverted owner index inside <code>PhaseAwareCachePolicy</code> lets a background watcher poll <code>PhaseMapSHM</code> every 0.25&nbsp;s (~20&nbsp;ns, even standalone without <code>BudgetSHM</code>): it immediately evicts exclusive chunks owned by <code>PHASE_CLOSED</code> agents (preserving <code>PHASE_SHARED</code> prefix blocks), relocates survivors out of &lt;50%-full slabs via dual-pinned lock-free copies, and <code>munmap()</code>s emptied slabs.</p>
  <p><b>Write-on-Evict Exclusive Spill:</b> Replacing <code>vLLM</code>&rsquo;s inclusive <code>fs</code> tier, <code>ExclusiveDiskSpillStore</code> writes blocks to NVMe <i>only</i> upon live Tier-2 DRAM eviction. Monotonic generation IDs (<code>&lt;hash&gt;.&lt;gen&gt;.kv</code>) eliminate unlink-vs-respill races, exact length checks reject torn reads, a 256&nbsp;MiB pending-write cap prevents heap OOMs during urgent shrinks, and <code>fdatasync</code> + <code>posix_fadvise(POSIX_FADV_DONTNEED)</code> (default on Linux in <code>v0.0.2</code>) prevents spill files from polluting host page cache.</p>

  <h3>3.3 Selectable Admission Pacing and <code>copackd</code> Proxy</h3>
  <p>Admission gating trades engine queue protection against external queueing wait. Rather than forcing one global policy, <code>copackd</code> (<code>copack-agents serve</code>) exposes three explicit admission regimes alongside base64-free multimodal token estimation, rolling-prefix warm detection (<code>msgs[:2]</code>), HMAC-SHA256 <code>cache_salt</code> isolation, and automatic <code>idle_close_ttl_s</code> reaping:</p>
  <ol>
    <li><b>Unpaced pass-through (<code>--max-inflight 0</code>, default):</b> Dispatches straight into the backend&rsquo;s native scheduler with 0&nbsp;ms gate wait while stamping VFT/QoS priorities and <code>PhaseMapSHM</code> phases&mdash;the best overall choice on native-priority <code>vLLM</code> under tight (&le;60&nbsp;s) SLOs (&sect;5.1).</li>
    <li><b>Static smooth-WFQ pacing (<code>--max-inflight C</code>, opt-in):</b> Bounds concurrency to <i>C</i>(<i>t</i>)&nbsp;&isin;&nbsp;[<i>C</i><sub>min</sub>, <i>C</i><sub>max</sub>] for extreme overcommit waves (<i>N</i>=256&ndash;512, batch budgets &ge;300&nbsp;s). Per-band caps grant <i>C</i>(<i>t</i>)+<i>R</i><sub>high</sub> to <code>HIGH</code>, <i>C</i>(<i>t</i>) to <code>NORMAL</code>, and <i>C</i>(<i>t</i>)&minus;<i>H</i><sub>batch</sub> to un-aged <code>BATCH</code>. Inspired by WFQ/GPS [10, 11], once wait <i>w<sub>i</sub></i> passes <i>W</i><sub>batch</sub> or <i>W</i><sub>cold</sub>, waiters promote into warm-<code>NORMAL</code> with continuous wait credit:
    <div class="eq-block">
      <div class="eq-row">
        <div class="eq-body"><i>c<sub>i</sub></i>(<i>t</i>) = <i>w<sub>i</sub></i> (warm <code>NORMAL</code>) &nbsp;|&nbsp; <i>w<sub>i</sub></i> &minus; <i>W</i><sub>cold</sub> (aged cold) &nbsp;|&nbsp; <i>w<sub>i</sub></i> &minus; <i>W</i><sub>batch</sub> (aged <code>BATCH</code>)</div>
        <div class="eq-num">(3)</div>
      </div>
    </div>
    eliminating discontinuous timeout-cliff priority inversion.</li>
    <li><b>Opt-in engine-agnostic auto-pacing (<code>--pacing-auto-engage</code>, default off):</b> To scale across 3B&ndash;70B models without engine-specific <code>/metrics</code> scrapes, it starts in 0-gate bypass (<code>engaged=False</code>) and tracks an affine token-normalized TTFT baseline [12]:
    <div class="eq-block">
      <div class="eq-row">
        <div class="eq-body"><i>&tau;&#771;<sub>i</sub></i> &nbsp;=&nbsp; TTFT<sub>ms,<i>i</i></sub> &thinsp;/&thinsp; (<i>L</i><sub>new,<i>i</i></sub> + <i>K</i><sub>0</sub>) &emsp; (<i>K</i><sub>0</sub> = 1024&nbsp;tok)</div>
        <div class="eq-num">(4)</div>
      </div>
    </div>
    where the 1024-token floor prevents short warm turns from falsely inflating <i>&tau;&#771;<sub>i</sub></i> relative to long cold prefills. It self-engages on &ge;3.0&times; normalized inflation (raw EWMA &ge;500&nbsp;ms), upstream timeout / HTTP 429/503, or an optional KV-byte burst guard (<code>--pacing-max-inflight-kv-gb</code>); anchors <i>C</i>(<i>t</i>) to 0.90&thinsp;<i>C</i><sub>sat</sub> (floor <i>C</i><sub>min</sub>=2) with <code>aimd_cooldown_s=1.5&nbsp;s</code>; keeps <code>HIGH</code> in bypass while shedding <code>BATCH</code> at 0.75&thinsp;<i>C</i>(<i>t</i>); and disengages after 5&nbsp;s at &le;1.6&times;. Optional backend <code>/metrics</code> stay off unless <code>--pacing-use-engine-metrics</code> is set.</li>
  </ol>
  <p><b>Portability Scope:</b> Pluggable backend and OS adapters (<code>SGLangAdapter</code> [3], <code>LlamaCppAdapter</code> [17], and <code>PortablePosixDriver</code>) are unit-tested against mocks; <i>all live hardware measurements run exclusively on Linux NVIDIA DGX Spark with <code>vLLM 0.35.0</code></i>.</p>

  <h2>4. Evaluation Methodology</h2>
  <p>All experiments run on a single-node <b>NVIDIA DGX Spark</b> (GB10 Blackwell, 121&nbsp;GiB unified LPDDR5X, 0&nbsp;B swap, 20 ARM64 cores, Ubuntu Linux, <code>cgroup v2</code>) serving Docker <code>vllm/vllm-openai:v0.35.0</code> (TP=1, <code>--enable-prefix-caching</code>, <code>--enforce-eager</code>). Containers, <code>/dev/shm/*</code>, and <code>/workspace/kvcache*</code> are wiped cleanly between runs. Coding fleets execute real AST-indexed Python <code>pytest</code> mutations across four cloned OSS repos (<code>click</code>, <code>flask</code>, <code>requests</code>, <code>httpx</code>) inside a zero-swap cgroup slice with SHA-256 verification (running a deterministic turn script rather than executing LLM-generated patches). Physical NVMe I/O is measured on resolved <code>dm-2</code>, and process RAM via <code>VmRSS</code> and <code>memory.stat</code>. Complete raw CSVs, JSON telemetry, and per-second traces are archived under <code>results/paper2_dgx_spark/</code> at <a href="https://github.com/abhipatnala/copack-agents">github.com/abhipatnala/copack-agents</a>.</p>
  <p><b>Two-Phase Controls &amp; Explicit Disclosures:</b> Every benchmark matches nominal host RAM (<i>M</i><sub>sb</sub>+<i>M</i><sub>T1</sub>+<i>M</i><sub>T2</sub>) identically and reports both Engine TTFT and end-to-end User TTFT (<code>gate_wait + engine_ttft</code>). Our dataset spans two phases: (1)&nbsp;<b>Zero-Confounder Real-SLO Sweep (E6, &sect;5.1)</b> enforces <code>fadvise_dontneed=True</code> (unmasked physical <code>dm-2</code> I/O), one unified 60&nbsp;s end-to-end deadline across all six arms, strict post-final-turn <code>VERIFY</code> ordering, and full controls (<code>Stock + Pacing</code>, <code>CoPack Unpaced</code>, <code>CoPack AutoPace</code>); (2)&nbsp;<b>Broad Mechanism &amp; Generality Suite (E1&ndash;E5, &sect;5.2&ndash;5.5)</b> ran earlier without <code>POSIX_FADV_DONTNEED</code> inside an uncapped Docker container and with <code>pacing_gate.acquire()</code> outside the 600&nbsp;s socket timeout (Static 50/50 also ran unpaced in E4a/E5b). Because Linux host page cache served part of buffered spill reads in E1/E3/E4a (while E2-R4 and E5a had 0 spills = zero confounder), we report <i>logical</i> spill GiB alongside physical <code>dm-2</code> GiB and never claim zero-error completion wins from confounded timeout placement.</p>

  <h2>5. Experimental Results</h2>
  <p>We structure our live DGX Spark evaluation (~12&nbsp;h total runtime, <code>seed=42</code>) around five research questions, leading with our cleanest zero-confounder real-SLO study (E6) before examining bidirectional breathing, causal ablations, steady-state scaling, and 32B/VLM generality. Across all 16 elastic traces, physical conservation (Eq.&nbsp;(1)) holds with <b>0 violations and 0 OOM kills</b>.</p>

  <h3>5.1 RQ1: Real-SLO Density, Physical SSD Wear, and Pacing Regimes (E6)</h3>
  <div class="takeaway"><b>Key finding:</b> Under a strict 60&nbsp;s end-to-end SLO with unmasked NVMe I/O (<code>fadvise_dontneed=True</code>), unpaced Elastic RAM + native <code>vLLM</code> priority (<code>CoPack Unpaced</code>) is the clear overall winner&mdash;doubling zero-error burst density (32&rarr;64), slashing <code>HIGH</code> p95 11.2&times;, passing all latency SLOs under overload, and cutting physical SSD writes 85.1%&ndash;94.7%.</div>
  <p>Experiment E6 compares six matched configurations in one 32.0&nbsp;GiB host pool on <code>Qwen2.5-Coder-7B</code> FP8 [13] (<code>--gpu-memory-utilization 0.20</code>) under a unified 60&nbsp;s deadline across Closed-Wave bursts (<i>N</i>=32, 64, 96) and Open-Loop Poisson arrivals (<i>N</i>=192 at &lambda;=0.5, 1.0/s), halting once error rate exceeds 5% (Table&nbsp;1, Fig.&nbsp;2). Four clear conclusions follow:</p>
  <ul>
    <li><b>True unmasked SSD endurance:</b> With <code>POSIX_FADV_DONTNEED</code> active on every spill I/O, all three elastic <code>CoPack</code> variants cut physical <code>dm-2</code> writes by <b>91.7%&ndash;94.7%</b> below saturation and <b>85.1%&ndash;85.8%</b> under overload, reaping 10&ndash;92 closed slabs per run.</li>
    <li><b>Unpaced Elastic RAM beats static gating under 60&nbsp;s SLOs:</b> Static <i>C</i>=48 gating added 17&ndash;29&nbsp;s external wait across Stock and CoPack, starving continuous batching. Dropping the gate while keeping elastic RAM, proactive reaping, and native priority (<code>CoPack Unpaced</code>) reaches 64/64 zero-error at <i>N</i>=64 (vs. Stock&rsquo;s timeout), 2.16&nbsp;s <code>HIGH</code> p95 (6.1&times; below <code>Stock + Pacing</code>), and at &lambda;=1.0/s the highest completions (165/192), fastest makespan (363.0&nbsp;s), and the <i>only</i> joint pass of 5&nbsp;s <code>HIGH</code> (2.63&nbsp;s) and 15&nbsp;s User (9.61&nbsp;s) SLOs.</li>
    <li><b>Single-GPU compute ceiling:</b> At <i>N</i>=96 and &lambda;=1.0/s, one GB10 pegs at 91%&ndash;95% GPU utilization (~120&nbsp;gen&nbsp;tok/s), bounding strict-60&nbsp;s steady-state arrival rate between 0.5 and 1.0&nbsp;agents/s across every baseline (0 OOMs).</li>
    <li><b>Honest opt-in auto-pacing trade-off:</b> Running 100% engine-agnostically (zero <code>/metrics</code> reads), <code>CoPack AutoPace</code> cleanly self-engaged and disengaged on every run (1&ndash;3 cycles) and achieved the tightest overload <code>HIGH</code> tail (2.29&ndash;2.46&nbsp;s) and lowest SSD writes (2.03/4.79&nbsp;GiB). Yet pre-saturation ramp-up watermarks underestimated true batch capacity (<i>C</i><sub>sat</sub>=22&ndash;29 vs. 48+), adding 30&ndash;47&nbsp;s gate wait to <code>NORMAL</code>/<code>BATCH</code> (128/192 at &lambda;=1.0/s)&mdash;motivating <code>--max-inflight 0</code> as default and <code>--pacing-auto-engage</code> strictly as opt-in.</li>
  </ul>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 1 (E6, RQ1):</b> Zero-confounder six-way 60&nbsp;s real-SLO sweep (32.0&nbsp;GiB matched pool, <code>Qwen2.5-Coder-7B</code> FP8, unified 60&nbsp;s deadline including gate wait, <code>fadvise_dontneed=True</code>, 0 OOMs across all 30 cells). Full <i>N</i>=32, 96 and &lambda;=0.5/s CSVs are in the GitHub repository.</div>
      <table>
        <thead>
          <tr>
            <th>Closed-Wave N=64 (Zero-Error Knee)</th>
            <th>Verified</th>
            <th>Makespan</th>
            <th>HIGH p95</th>
            <th>NORM p95</th>
            <th>User p95 (Gate)</th>
            <th>dm-2 Write</th>
            <th>N<sub>max</sub> (0E / H5)</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Stock <code>vLLM</code> (unpaced)</td><td>63/64 (1 TO)</td><td>215.9 s</td><td>24.2 s</td><td>19.5 s</td><td>19.6 s (0.0 s)</td><td>12.07 GiB</td><td>32 / 0</td></tr>
          <tr><td>Stock <code>vLLM</code> + Pacing (<i>C</i>=48)</td><td><b>64/64</b></td><td>205.3 s</td><td>13.2 s</td><td>20.2 s</td><td>21.2 s (17.1 s)</td><td>12.46 GiB</td><td>64 / 0</td></tr>
          <tr><td>Static 50/50 + Pacing (<i>C</i>=48)</td><td><b>64/64</b></td><td>209.1 s</td><td>10.0 s</td><td>19.5 s</td><td>21.4 s (18.3 s)</td><td>12.46 GiB</td><td>64 / 32</td></tr>
          <tr><td>CoPack Static (<i>C</i>=48)</td><td><b>64/64</b></td><td><b>202.9 s</b></td><td>9.50 s</td><td>19.5 s</td><td>21.9 s (17.0 s)</td><td>0.96 GiB</td><td>64 / 32</td></tr>
          <tr class="hl"><td>CoPack Unpaced (<i>C</i>=0, default)</td><td><b>64/64</b></td><td>214.3 s</td><td><b>2.16 s</b></td><td><b>13.3 s</b></td><td>22.3 s (<b>0.0 s</b>)</td><td><b>0.95 GiB</b></td><td><b>64 / 64</b></td></tr>
          <tr><td>CoPack AutoPace (opt-in, no <code>/metrics</code>)</td><td><b>64/64</b></td><td>203.4 s</td><td>2.35 s</td><td>26.1 s</td><td>32.7 s (30.1 s)</td><td>0.96 GiB</td><td><b>64 / 64</b></td></tr>
          <tr class="subhdr">
            <td>Open-Loop Poisson &lambda;=1.0/s (N=192)</td>
            <td>Verified</td>
            <td>Makespan</td>
            <td>HIGH p95</td>
            <td>NORM p95</td>
            <td>User p95 (Gate)</td>
            <td>dm-2 Write</td>
            <td>SLOs (&le;5s / &le;15s)</td>
          </tr>
          <tr><td>Stock <code>vLLM</code> (unpaced)</td><td>164/192</td><td>370.5 s</td><td>16.3 s</td><td>17.5 s</td><td>18.1 s (0.0 s)</td><td>33.72 GiB</td><td>&cross; / &cross;</td></tr>
          <tr><td>Stock <code>vLLM</code> + Pacing (<i>C</i>=48)</td><td>161/192</td><td>391.0 s</td><td>6.08 s</td><td>21.9 s</td><td>30.3 s (28.8 s)</td><td>35.13 GiB</td><td>&cross; / &cross;</td></tr>
          <tr><td>Static 50/50 + Pacing (<i>C</i>=48)</td><td>162/192</td><td>379.4 s</td><td>3.33 s</td><td>24.7 s</td><td>29.5 s (26.9 s)</td><td>34.55 GiB</td><td>&check; / &cross;</td></tr>
          <tr><td>CoPack Static (<i>C</i>=48)</td><td>161/192</td><td>374.4 s</td><td>2.79 s</td><td>27.3 s</td><td>31.2 s (28.6 s)</td><td>4.86 GiB</td><td>&check; / &cross;</td></tr>
          <tr class="hl"><td>CoPack Unpaced (<i>C</i>=0, default)</td><td><b>165/192</b></td><td><b>363.0 s</b></td><td>2.63 s</td><td><b>5.42 s</b></td><td><b>9.61 s (0.0 s)</b></td><td>5.02 GiB</td><td><b>&check; / &check;</b></td></tr>
          <tr><td>CoPack AutoPace (opt-in, no <code>/metrics</code>)</td><td>128/192</td><td>415.6 s</td><td><b>2.29 s</b></td><td>47.3 s</td><td>47.3 s (46.8 s)</td><td><b>4.79 GiB</b></td><td>&check; / &cross;</td></tr>
        </tbody>
      </table>
      <div class="tbl-note">At <i>N</i>=32 and &lambda;=0.5/s, all six arms reach 100% completion (0 errors), with elastic <code>CoPack</code> cutting physical <code>dm-2</code> writes &minus;91.7% (0.54 vs. 6.50&nbsp;GiB) and &minus;94.7% (2.03&ndash;2.04 vs. 38.55&nbsp;GiB). At &lambda;=1.0/s, GPU util is 91%&ndash;95% across all arms (115&ndash;123&nbsp;gen&nbsp;tok/s).</div>
    </div>
  </div>
  <div class="span-all">
    <div class="fig-box">{fig_e6}</div>
    <div class="caption"><b>Figure 2:</b> Experiment E6 (RQ1) zero-confounder six-way 60&nbsp;s real-SLO sweep (32.0&nbsp;GiB pool, <code>fadvise_dontneed=True</code>). (a)&nbsp;At <i>N</i>=64, <code>CoPack Unpaced</code> achieves 64/64 zero-error completion, 2.16&nbsp;s <code>HIGH</code> p95 (11.2&times; below Stock, 6.1&times; below <code>Stock + Pacing</code>), and &minus;92.1% unmasked physical SSD writes. (b)&nbsp;At overloaded &lambda;=1.0/s, <code>CoPack Unpaced</code> uniquely passes both the 15&nbsp;s User and 5&nbsp;s <code>HIGH</code> SLOs with the highest completions.</div>
  </div>

  <h3>5.2 RQ2: Bidirectional Elastic Breathing Under Phase Shifts (E3)</h3>
  <div class="takeaway"><b>Key finding:</b> <code>CoPack</code> shifts 14&nbsp;GiB of physical host memory bidirectionally between KV slabs and sandboxes in 4.2&nbsp;s with zero conservation violations, cutting total makespan &minus;8.4% and logical KV disk reads &minus;90.8% versus <code>Static 50/50</code>.</div>
  <p>Experiment E3 alternates three waves in one matched 24.0&nbsp;GiB pool: Wave&nbsp;1 launches 56 long-context LLM agents (48 close, 8 stay hot); Wave&nbsp;2 injects an 80-sandbox coding burst alongside the 8 survivors; Wave&nbsp;3 launches 56 new LLM agents (Fig.&nbsp;3). During Wave&nbsp;1, <code>CoPack</code> expanded Tier-2 KV from 8&rarr;17&nbsp;GiB in proportional 2&nbsp;GiB steps. Before Wave&nbsp;2 arrived, proactive reaping purged closed Wave-1 KV to 3.1&nbsp;GiB; within <b>4.2&nbsp;s</b> of the sandbox burst, the orchestrator swung the sandbox cap 3.0&rarr;17.0&nbsp;GiB while unmapping Tier-2 down to 3.0&nbsp;GiB (112 slabs / 28.0&nbsp;GiB freed across the run, including one safe pinned-slot rollback and 2 live survivor evacuations), then flowed memory back to 17.0&nbsp;GiB KV for Wave&nbsp;3. Against <code>Static 50/50</code> (369.2&nbsp;s), <code>CoPack</code> cut makespan <b>&minus;8.4%</b> (338.3&nbsp;s) and logical KV disk reads <b>&minus;90.8%</b> (75.6&rarr;6.9&nbsp;GiB).</p>
  <p><i>Honest trade-off:</i> Wave&nbsp;2 lasted only 9&nbsp;s (5.2&nbsp;GiB live sandbox peak). Because <code>Static 50/50</code> held 12&nbsp;GiB pre-allocated for sandboxes while <code>CoPack</code> grew reactively from 3&nbsp;GiB, Static had fewer Wave-2 freezes (18 vs. 27) and faster wake p95 (5.04 vs. 6.93&nbsp;s), though <code>CoPack</code> still beat <code>Elastic-Basic</code> (44 freezes, 9.11&nbsp;s wake).</p>

  <div class="span-all">
    <div class="fig-box">{fig_e3}</div>
    <div class="caption"><b>Figure 3:</b> Experiment E3 (RQ2) live 3-wave bidirectional KV&harr;Sandbox breathing (24.0&nbsp;GiB matched pool). (a)&nbsp;Sub-second trace showing 3.0&nbsp;&harr;&nbsp;17.0&nbsp;GiB swings in both directions and measured <code>vLLM</code> OS RSS stepping down with <code>munmap()</code>. (b)&nbsp;Outcome comparison across <code>Static 50/50</code>, <code>Elastic-Basic</code>, and <code>CoPack</code> (W1/W3 TTFT omitted due to a Phase&nbsp;I harness logging bug now fixed in <code>v0.0.2</code>).</div>
  </div>

  <h3>5.3 RQ3: Matched-Memory Efficiency and Mechanism Ablation (E1 &amp; E2)</h3>
  <div class="takeaway"><b>Key finding:</b> Against every static split in a matched 24.0&nbsp;GiB pool (E1), <code>CoPack</code> slashes logical KV disk reads 84.9%&ndash;93.4%; single-factor ablation (E2) isolates each mechanism&rsquo;s causal share&mdash;exclusive spill cuts SSD writes &minus;71.0%, proportional control cuts resizes 3.6&times;, and smooth-WFQ aging cuts <code>BATCH</code> p95 &minus;64.3%.</div>
  <p>Table&nbsp;2 and Figs.&nbsp;4&ndash;5 summarize our <i>N</i>=192 coding-fleet comparison (858 turns, 192/192 verified, 0 errors). In E1, <code>CoPack</code> beats all three static splits on both makespan (585.3 vs. 597&ndash;615&nbsp;s) and logical KV disk reads (15.4 vs. 102&ndash;232&nbsp;GiB), while cutting logical KV reads &minus;84.9% and <code>HIGH</code> p95 10.6&times; relative to Stock <code>vLLM</code>. Honestly, however, out-of-tree Tier-1&harr;Tier-2 DRAM copying (214&nbsp;GiB transferred) plus external pacing wait (90.9&nbsp;s p95) adds +6.5% makespan and +16.6% overall User p95 relative to uncontended Stock <code>vLLM</code>&mdash;a copy tax we analyze in &sect;6.</p>
  <p>The single-factor ladder (R0&rarr;R5) pinpoints each mechanism cleanly: proactive reaping (R1) cuts Tier-2 evictions 9.3&times; (82 slabs freed) yet cannot stop inclusive <code>fs</code> from mirroring 48.6&nbsp;GiB of SSD writes; exclusive spill (R2) drops physical NVMe writes <b>&minus;71.0%</b>; proportional steps (R3) cut resize shifts 3.6&times; (32&rarr;9); unaged pacing (R4) achieves <b>0 evictions and 0 disk spills</b> (zero page-cache confounder, &minus;88.0% SSD writes) but starves <code>BATCH</code> to 313.3&nbsp;s; and smooth WFQ aging (R5) slashes <code>BATCH</code> p95 <b>&minus;64.3%</b> (111.7&nbsp;s) and reaches the fastest makespan (585.3&nbsp;s) while trading 15.4&nbsp;GiB of exclusive spills as aged <code>BATCH</code> turns overlap with <code>NORMAL</code>.</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 2 (E1 &amp; E2, RQ3):</b> Matched 24.0&nbsp;GiB pool at <i>N</i>=192 (858 turns, 192/192 verified, 0 errors across all rows). Full per-tier counters are in <code>results/paper2_dgx_spark/</code>.</div>
      <table>
        <thead>
          <tr>
            <th>Condition (24.0 GiB matched, N=192)</th>
            <th>Makespan</th>
            <th>User p95 (Eng)</th>
            <th>HIGH p95</th>
            <th>BATCH p95</th>
            <th>Logical KV R</th>
            <th>dm-2 R / W</th>
            <th>Shf</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Stock <code>vLLM</code> (12G SB / 12G T1 + <code>fs</code>)</td><td><b>549.6 s</b></td><td><b>80.4 s</b> (80.4 s)</td><td>83.8 s</td><td><b>77.6 s</b></td><td>101.8 GiB</td><td>105.1 / 42.3 GiB</td><td>0</td></tr>
          <tr><td>Static 50/50 (12G SB / 4G+8G + <code>fs</code>, paced)</td><td>599.6 s</td><td>94.4 s (26.1 s)</td><td>4.4 s</td><td>108.3 s</td><td>120.4 GiB</td><td>122.4 / 40.7 GiB</td><td>0</td></tr>
          <tr><td>Static SB-Hvy (16G SB / 4G+4G + <code>fs</code>, paced)</td><td>597.0 s</td><td>90.7 s (23.1 s)</td><td>4.4 s</td><td>105.2 s</td><td>232.0 GiB</td><td>233.3 / 39.8 GiB</td><td>0</td></tr>
          <tr><td>Static KV-Hvy (6G SB / 4G+14G + <code>fs</code>, paced)</td><td>615.2 s</td><td>91.5 s (21.8 s)</td><td><b>4.3 s</b></td><td>112.2 s</td><td>102.4 GiB</td><td>107.7 / 45.3 GiB</td><td>0</td></tr>
          <tr class="sep"><td>R0: Elastic-Basic (<code>step=1</code>, lazy, <code>fs</code>, unpaced)</td><td>590.5 s</td><td>102.7 s (102.7 s)</td><td>5.0 s</td><td>252.1 s</td><td>18.2 GiB</td><td>26.0 / 47.9 GiB</td><td>32</td></tr>
          <tr><td>R1: +Proactive Reap &amp; Compact (82 slabs freed)</td><td>625.6 s</td><td>84.9 s (84.9 s)</td><td>5.2 s</td><td>263.4 s</td><td>16.0 GiB</td><td>24.4 / 48.6 GiB</td><td>32</td></tr>
          <tr><td>R2: +Exclusive Write-on-Evict Spill</td><td>605.2 s</td><td>93.0 s (93.0 s)</td><td><b>3.9 s</b></td><td>251.9 s</td><td>2.8 GiB</td><td>8.6 / 14.1 GiB</td><td>32</td></tr>
          <tr><td>R3: +Proportional Multi-Slab Steps</td><td>592.1 s</td><td>87.1 s (87.1 s)</td><td>4.1 s</td><td>246.7 s</td><td>2.3 GiB</td><td>7.7 / 12.5 GiB</td><td><b>9</b></td></tr>
          <tr><td>R4: +Pacing Unaged (0 evictions, 0 spills<sup>&dagger;</sup>)</td><td>614.6 s</td><td>139.0 s (<b>9.4 s</b>)</td><td>4.9 s</td><td>313.3 s</td><td><b>0.0 GiB</b></td><td><b>3.2 / 5.1 GiB</b></td><td><b>9</b></td></tr>
          <tr class="hl"><td>R5: +Smooth WFQ Aging (CoPack Full)</td><td><b>585.3 s</b></td><td>93.8 s (10.8 s)</td><td>7.9 s</td><td>111.7 s</td><td>15.4 GiB</td><td>8.3* / 27.4 GiB</td><td><b>9</b></td></tr>
        </tbody>
      </table>
      <div class="tbl-note">*Phase&nbsp;I buffered spill reads hit Linux page cache (&sect;4); compare <b>Logical KV R</b> (&minus;84.9% vs. Stock). <sup>&dagger;</sup>R4 has 0 spills (zero page-cache confounder).</div>
    </div>
  </div>
  <div class="span-all">
    <div class="fig-box">{fig_e1}</div>
    <div class="caption"><b>Figure 4:</b> Experiment E1 (RQ3) and Two-Tier Policy Inversion evidence. (a)&nbsp;Matched 24.0&nbsp;GiB NVMe read comparison. (b)&nbsp;Apples-to-apples <code>Static 50/50</code> v1 (1.5&nbsp;GiB Tier-1 <code>auto_belady</code>) vs. v2 (4.0&nbsp;GiB Tier-1 <code>low_queue</code>): &minus;67.8% evictions and &minus;40.6% makespan (&sect;6).</div>
  </div>

  <div class="span-all">
    <div class="fig-box">{fig_e2}</div>
    <div class="caption"><b>Figure 5:</b> Experiment E2 (RQ3) single-factor mechanism ablation across R0&ndash;R5. Exclusive spill (R2) eliminates write-through duplication, proportional steps (R3) cut shifts 3.6&times;, unaged pacing (R4) hits 0 spills at severe <code>BATCH</code> starvation (313&nbsp;s), and smooth WFQ (R5) cuts <code>BATCH</code> p95 &minus;64.3% and achieves the fastest makespan.</div>
  </div>

  <h3>5.4 RQ4: Steady-State Endurance and <i>N</i>=512 Overcommit (E5a &amp; E5b)</h3>
  <div class="takeaway"><b>Key finding:</b> Under continuous open-loop arrivals (E5a), proactive reaping achieves zero drift, zero disk spills, and &minus;94.5% physical SSD writes; at extreme <i>N</i>=512 overcommit (E5b), elastic swapping cuts logical KV reads &minus;84.7% while highlighting the fairness&ndash;endurance trade-off.</div>
  <p><b>Confounder-Free Steady State (E5a, <i>N</i>=256 at 0.5/s, 32&nbsp;GiB):</b> Across an 8.5-minute stream generating ~50&nbsp;GiB cumulative KV, proactive reaping recycled 103 slabs (25.8&nbsp;GiB), holding live Tier-2 memory flat below 13.3&nbsp;GiB with <b>0 evictions and 0 disk spills</b> (Table&nbsp;3, Fig.&nbsp;6a). True physical NVMe writes plunged <b>&minus;94.5%</b> (51.1&rarr;2.83&nbsp;GiB), <code>HIGH</code> p95 improved 2.3&times; (3.22&nbsp;s), and <code>NORMAL</code> p95 dropped &minus;25.1% (5.69&nbsp;s), trading +2.6% makespan, +14.7% overall User p95, and 4.7&times; slower <code>BATCH</code> p95.</p>
  <p><b>Extreme Overcommit (E5b, <i>N</i>=512, 66.3&nbsp;GiB nominal SB in 48&nbsp;GiB):</b> Executing 21 bidirectional shifts and freeing 203 slabs (50.8&nbsp;GiB), <code>CoPack</code> served 526&nbsp;GiB from Tier-2 DRAM and cut logical KV reads <b>&minus;84.7%</b> (&minus;82.7% physical <code>dm-2</code>) and <code>HIGH</code> p95 18.5&times; (Fig.&nbsp;6b). Honest trade-offs: completing all 2,352 turns with aged <code>BATCH</code> overlap raised physical SSD writes +18.5% vs. Stock&rsquo;s aborted run and nudged User p95 +2.2%; per &sect;4, we make no zero-error completion claim from E5b&rsquo;s un-unified 600&nbsp;s socket timeout.</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 3 (E5, RQ4):</b> Zero-spill open-loop Poisson steady state (E5a, 32&nbsp;GiB) and high-density <i>N</i>=512 overcommit (E5b, 48&nbsp;GiB).</div>
      <table>
        <thead>
          <tr>
            <th>Suite &amp; Condition</th>
            <th>Verified (Err)</th>
            <th>Makespan</th>
            <th>User p95 (Eng)</th>
            <th>HIGH p95</th>
            <th>BATCH p95</th>
            <th>Logical KV R</th>
            <th>dm-2 R / W</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>E5a: Stock <code>vLLM</code> (16G / 16G + <code>fs</code>)</td><td>256/256 (0)</td><td><b>735.9 s</b></td><td><b>7.67 s</b> (7.67 s)</td><td>7.37 s</td><td><b>7.9 s</b></td><td>4.09 GiB</td><td>4.13 / 51.14 GiB</td></tr>
          <tr class="hl"><td>E5a: CoPack (32G, 0 spills, 103 slabs)</td><td><b>256/256 (0)</b></td><td>755.3 s</td><td>8.80 s (<b>4.46 s</b>)</td><td><b>3.22 s</b></td><td>37.3 s</td><td><b>0.00 GiB</b></td><td><b>0.96 / 2.83 GiB</b></td></tr>
          <tr class="sep warn"><td>E5b: Stock <code>vLLM</code> (24G / 24G + <code>fs</code>)</td><td>500/512 (15)<sup>&dagger;</sup></td><td>1,356.7 s<sup>&ddagger;</sup></td><td><b>345.5 s</b> (345.5 s)</td><td>353.2 s</td><td><b>318.1 s</b></td><td>621.2 GiB</td><td>634.7 / <b>119.6 GiB</b></td></tr>
          <tr class="warn"><td>E5b: Static 50/50 (unpaced<sup>&dagger;</sup>, 24G / 4+20G)</td><td>403/512 (109)<sup>&dagger;</sup></td><td>1,243.8 s<sup>&ddagger;</sup></td><td>274.0 s (274.0 s)</td><td><b>5.8 s</b></td><td>1.3 s<sup>&dagger;</sup></td><td>308.9 GiB</td><td>319.0 / 95.8 GiB</td></tr>
          <tr class="hl"><td>E5b: CoPack (48G, 203 slabs freed)</td><td><b>512/512 (0)</b><sup>&dagger;</sup></td><td>1,540.3 s</td><td>353.2 s (<b>28.0 s</b>)</td><td>19.1 s</td><td>430.2 s</td><td><b>94.8 GiB</b></td><td><b>109.8</b> / 141.6 GiB</td></tr>
        </tbody>
      </table>
      <div class="tbl-note"><sup>&ddagger;</sup>Aborted early by socket timeouts. <sup>&dagger;</sup>Phase&nbsp;I timeout-placement confounder: gate wait sat outside the 600&nbsp;s socket timeout while Static ran unpaced (&sect;4).</div>
    </div>
  </div>
  <div class="span-all">
    <div class="fig-box">{fig_e5}</div>
    <div class="caption"><b>Figure 6:</b> Experiment E5 (RQ4): (a)&nbsp;Confounder-free steady-state E5a holds Tier-2 below 13.3&nbsp;GiB with 0 spills and &minus;94.5% physical SSD writes. (b)&nbsp;High-density <i>N</i>=512 showdown (E5b) cuts logical KV reads &minus;84.7% (&minus;82.7% <code>dm-2</code>) and <code>HIGH</code> p50 53.5&times;.</div>
  </div>

  <h3>5.5 RQ5: 32B Model Scaling and Multimodal VLM Generality (E4a &amp; E4b)</h3>
  <div class="takeaway"><b>Key finding:</b> Geometry-aligned 512&nbsp;MiB slabs scale cleanly to 64-layer <code>Qwen2.5-32B-FP8</code> (2.80&nbsp;TiB Tier-2 hits, &minus;83.3% logical KV reads), while standalone <code>copackd</code> cuts multimodal VLM <code>HIGH</code> alerts 31&times; with zero client edits&mdash;yet tight slot caps regress cold <code>GUI</code>/<code>API</code> turns.</div>
  <p>On 64-layer 32B FP8 [14] (E4a, 32&nbsp;MiB KV blocks, <i>N</i>=64 in 32&nbsp;GiB; Table&nbsp;4, Fig.&nbsp;7a), sandboxes peaked at just 8.25&nbsp;GiB while KV demand hit ~47&nbsp;GiB. <code>CoPack</code> dynamically shifted 13 slabs to Tier-2 (24&nbsp;GiB KV), served <b>2.80&nbsp;TiB</b> from DRAM (100% slab packing, 65 slabs freed), cut logical KV reads <b>&minus;83.3%</b>, and cut <code>HIGH</code> p95 6.6&times;, while paying an +11.3% makespan copy tax (+6.3% User p95) vs. Stock.</p>
  <p>On multimodal <code>Qwen2.5-VL-7B</code> [15] (E4b, 88 mixed GUI, RAG, API, alert, and batch agents; Table&nbsp;4, Fig.&nbsp;7b), standalone <code>copackd</code> cut <code>HIGH</code> p50/p95 <b>31.0&times;/25.4&times;</b> (1.05/1.32&nbsp;s), held <code>RAG</code> flat (7.2&nbsp;s), and TTL-reaped 88/88 sessions (7 slabs freed), yet reserving 8 of <code>max_inflight=16</code> slots for <code>HIGH</code> severely slowed cold rolling <code>GUI</code> (5.7&times;) and stateless <code>API</code> (45.7&times;) classes&mdash;further reinforcing why tight static gating should never be default.</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 4 (E4, RQ5):</b> Generality across 64-layer 32B FP8 (E4a, 32&nbsp;GiB pool) and live multimodal VLM via standalone <code>copackd</code> (E4b, 88 agents, 20&nbsp;GiB KV pool).</div>
      <table>
        <thead>
          <tr>
            <th>E4a: Qwen2.5-32B-FP8 (N=64, 32 GiB)</th>
            <th>Verified (Err)</th>
            <th>Makespan</th>
            <th>User p95 (Eng)</th>
            <th>HIGH p95</th>
            <th>BATCH p95</th>
            <th>Logical KV R</th>
            <th>dm-2 R / W</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Stock <code>vLLM</code> (16G / 16G + <code>fs</code>)</td><td>64/64 (0)</td><td><b>1,585.8 s</b></td><td><b>240.0 s</b> (240.0 s)</td><td>254.8 s</td><td><b>234.2 s</b></td><td>262.9 GiB</td><td>262.9 / 53.9 GiB</td></tr>
          <tr class="warn"><td>Static 50/50 (unpaced<sup>&dagger;</sup>, 16G / 4+12G)</td><td>51/64 (13)<sup>&dagger;</sup></td><td>1,980.7 s</td><td>240.7 s (240.7 s)</td><td><b>15.9 s</b></td><td>6.7 s<sup>&dagger;</sup></td><td>996.1 GiB</td><td>996.1 / 46.4 GiB</td></tr>
          <tr class="hl"><td>CoPack (512M slabs, 65 slabs freed)</td><td><b>64/64 (0)</b><sup>&dagger;</sup></td><td>1,765.4 s</td><td>255.2 s (<b>113.4 s</b>)</td><td>38.6 s</td><td>291.3 s</td><td><b>43.8 GiB</b></td><td><b>6.2* / 39.7 GiB</b></td></tr>
          <tr class="subhdr">
            <td>E4b: Qwen2.5-VL-7B (88 agents, 20 GiB)</td>
            <td>Active Time</td>
            <td>HIGH p50/p95</td>
            <td>RAG p50</td>
            <td>GUI p50</td>
            <td>API p50</td>
            <td>BATCH p95</td>
            <td>Reap / Slabs</td>
          </tr>
          <tr><td>Direct <code>vLLM</code> (Stock FCFS)</td><td><b>52.8 s</b></td><td>32.5 / 33.5 s</td><td>7.2 s</td><td><b>3.0 s</b></td><td><b>0.77 s</b></td><td><b>34.1 s</b></td><td>0 / 0</td></tr>
          <tr class="hl"><td>CoPack Proxy (<code>copackd</code>, <i>C</i>=16)</td><td>57.3 s (+8.6%)</td><td><b>1.05 / 1.32 s</b></td><td><b>7.2 s</b></td><td>17.4 s</td><td>35.1 s</td><td>37.9 s</td><td><b>128 / 7</b></td></tr>
        </tbody>
      </table>
      <div class="tbl-note">*Buffered spill reads in E4a hit Linux page cache (85.9%); compare <b>Logical KV R</b> (&minus;83.3% vs. Stock). <sup>&dagger;</sup>Phase&nbsp;I un-unified timeout confounder (&sect;4).</div>
    </div>
  </div>
  <div class="span-all">
    <div class="fig-box">{fig_e4}</div>
    <div class="caption"><b>Figure 7:</b> Experiment E4 (RQ5): (a)&nbsp;On 64-layer <code>Qwen2.5-32B-FP8</code>, <code>CoPack</code> serves 2.80&nbsp;TiB from Tier-2 DRAM and cuts logical KV reads &minus;83.3% while paying an +11.3% makespan copy tax. (b)&nbsp;On live <code>Qwen2.5-VL-7B</code> via <code>copackd</code>, <code>HIGH</code> alerts speed up 31&times; while tight <code>max_inflight=16</code> regresses cold <code>GUI</code> and <code>API</code> classes.</div>
  </div>

  <h2>6. Design Lessons for Unified-Memory Serving</h2>
  <p>Twelve hours of live DGX Spark stress testing surfaced four generalizable systems principles for unified-memory LLM co-location stacks (summarized in Table&nbsp;5).</p>
  <p class="lesson-box"><b>1. Heterogeneous Cache Tiers Must Not Share One Eviction Policy (<i>Two-Tier Policy Inversion</i>).</b> Our initial E1 run stacked <code>auto_belady</code> on both a 1.5&nbsp;GiB Tier-1 buffer and Tier-2 slabs, causing <code>Static 50/50</code> makespan to double to 1,009.7&nbsp;s (98.4% of 142k Tier-1 evictions were active <code>THINKING</code> prefills). Because <code>auto_belady</code> scores queued prefills as farther-in-future than short tool calls, Tier-1 evicted blocks staging for prefill to protect <code>ACTING</code> blocks already durable in Tier-2. Specializing Tier-1 to <code>low_queue</code> (4&nbsp;GiB) cut evictions &minus;67.8% and makespan &minus;40.6% (Fig.&nbsp;4b; noting size and policy changed together). This principle generalizes to all multi-tier KV stores (<code>vLLM</code>, <code>LMCache</code> [6], <code>Mooncake</code> [5], <code>CachedAttention</code> [4]).</p>
  <p class="lesson-box"><b>2. Unified Memory Eliminates PCIe Copies, Not Engine-Internal DRAM Copies.</b> Across E1 and E4a, <code>CoPack</code> cut logical KV disk reads 83%&ndash;85% yet ran 6.5%&ndash;11.3% slower than Stock because out-of-tree elasticity sits behind a startup-pinned Tier-1 buffer, paying a CPU&harr;CPU <code>memcpy</code> on every store and promotion (2.80&nbsp;TiB in E4a). <b>Recommendation for engine authors (<code>vLLM</code> [2], <code>SGLang</code> [3]):</b> make the <i>primary Tier-1 CPU KV allocator</i> natively <code>mmap</code>/<code>munmap</code> slab-elastic to capture both zero-copy speed and cross-boundary elasticity.</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 5:</b> Summary of generalizable systems lessons distilled from live NVIDIA DGX Spark stress testing (E1&ndash;E6).</div>
      <table class="lessons-tbl">
        <thead>
          <tr>
            <th style="width:17%;">Lesson</th>
            <th style="width:28%;">Observed Pathology</th>
            <th style="width:26%;">Root Cause</th>
            <th style="width:29%;">Actionable Design Rule</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><b>1. Tier-Specialized Eviction</b></td>
            <td>Stacking <code>auto_belady</code> on Tier-1 + Tier-2 doubled makespan (1,010&nbsp;s, 98.4% <code>THINKING</code> evictions; Fig.&nbsp;4b).</td>
            <td>Small DMA staging tier evicted imminent prefills to protect <code>ACTING</code> blocks already durable in Tier-2.</td>
            <td>Use <code>low_queue</code> on transient staging gateways and long-horizon eviction (<code>auto_belady</code>) only on retention tiers.</td>
          </tr>
          <tr>
            <td><b>2. Native Slab-Elastic Tier-1</b></td>
            <td>Out-of-tree Tier-2 cut logical SSD reads 83%&ndash;85% yet paid +6.5%&ndash;11.3% makespan vs. Stock.</td>
            <td>Copying 0.2&ndash;2.8&nbsp;TiB across Tier-1&harr;Tier-2 DRAM costs more than uncontended local NVMe.</td>
            <td>Make <code>vLLM</code>/<code>SGLang</code>&rsquo;s <i>primary</i> CPU KV allocator natively <code>mmap</code>/<code>munmap</code> slab-elastic (zero extra copy).</td>
          </tr>
          <tr>
            <td><b>3. Domain-Matched Signals</b></td>
            <td>Raw <code>memory.current</code> held 0.9&ndash;2.7&nbsp;GiB ghost cache at 0&nbsp;MiB live RAM; GPU HBM stayed 99.9% full.</td>
            <td>Exited <code>inactive_file</code> cache fools cgroup reads; adding host DRAM cannot relieve saturated GPU HBM.</td>
            <td>Control sandboxes on <i>M</i><sub>eff</sub> (Eq.&nbsp;2) + <code>memory.reclaim</code>; drive host elasticity solely from Tier-2 fill/evicts.</td>
          </tr>
          <tr>
            <td><b>4. Know When Not to Pace</b></td>
            <td>Static <i>C</i>=48 added 17&ndash;29&nbsp;s wait; black-box auto-pacing clamped <i>C</i><sub>sat</sub>=22 (47&nbsp;s wait, 128/192).</td>
            <td>External gates starve native continuous batchers; pre-saturation latency watermarks underestimate GPU batching.</td>
            <td>Default unpaced (<code>--max-inflight 0</code>) on native-priority engines; opt into WFQ for <i>N</i>&ge;256 or <code>--pacing-auto-engage</code> for non-priority engines.</td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>

  <p class="lesson-box"><b>3. Control-Plane Signals Must Match the Actuated Resource Domain.</b> At run end with strictly 0&nbsp;MiB live sandbox memory, raw <code>cgroup v2</code> <code>memory.current</code> still reported 0.9&ndash;2.7&nbsp;GiB of dead <code>inactive_file</code> page cache, while GPU KV stayed pegged at 99.9%&ndash;100% by design. Orchestrators must strip clean cache via Eq.&nbsp;(2) + <code>memory.reclaim</code> [16], drive host-DRAM elasticity strictly from Tier-2 fill/evicts rather than GPU HBM occupancy, and reserve <code>drain_urgent</code> for physical PSI or OOM emergencies.</p>
  <p class="lesson-box"><b>4. Know When Not to Pace (Pacing Regimes Across SLOs and Engines).</b> E2 proves concurrency pacing is a strong memory-safety primitive (0 spills in R4; &minus;64.3% <code>BATCH</code> p95 via smooth WFQ in R5), yet E6 reveals its real-SLO cost: on native-priority engines (<code>vLLM</code>), unpaced Elastic RAM (<code>--max-inflight 0</code>) beats static gating and black-box auto-pacing on completions, User p95, and <code>NORMAL</code> p95 while matching <code>HIGH</code> protection (2.16&ndash;2.63&nbsp;s). Operators should default to <b>unpaced</b> on native-priority engines under tight SLOs, opt into <b>static smooth-WFQ pacing</b> for <i>N</i>&ge;256 batch overcommit, and opt into <b>engine-agnostic <code>--pacing-auto-engage</code></b> on backends without native priority queues (<code>llama.cpp</code>, Ollama, MLX) or strict <code>HIGH</code>-isolation deployments.</p>

  <h2>7. Threats to Validity and Related Work</h2>
  <p><b>Confounders Closed vs. Open Limitations:</b> Phase&nbsp;II (E6) directly closed four Phase&nbsp;I threats: <code>fadvise_dontneed=True</code> confirmed &minus;85.1% to &minus;94.7% unmasked physical SSD write savings; unified 60&nbsp;s deadlines removed timeout-placement bias; <code>Stock + Pacing</code> and <code>CoPack Unpaced</code> isolated elastic RAM from gating; and strict post-final-turn <code>VERIFY</code> fixed E5b&rsquo;s accounting artifact. Four limitations remain: (1)&nbsp;<i>Phase&nbsp;I Re-Runs:</i> re-running 32B (E4a) and <i>N</i>=512 (E5b) with <code>fadvise_dontneed=True</code>, container memory caps, and unified deadlines; (2)&nbsp;<i>Single-Seed &amp; Harness Scope:</i> deterministic <code>seed=42</code> (~12&nbsp;h Spark runtime) without multi-seed variance bars, E3&rsquo;s short 9&nbsp;s Wave-2 burst without Stock, E4b&rsquo;s spliced baseline, Lesson&nbsp;1&rsquo;s paired size+policy change, and deterministic <code>pytest</code> turns; (3)&nbsp;<i>Throughput-Knee Auto-Pacing:</i> probing <i>d</i>(tok/s)/<i>dC</i> inside <code>--pacing-auto-engage</code> to avoid ramp-up under-clamping; and (4)&nbsp;<i>TP=1 &amp; Engine Scope:</i> live runs cover one Linux DGX Spark with <code>vLLM 0.35.0</code> (live <code>LMCache</code>, <code>SGLang</code>, <code>llama.cpp</code>, Strix Halo, and Apple Silicon remain future work).</p>
  <p><b>Related Work:</b> PagedAttention [2], SGLang RadixAttention [3], CachedAttention [4], Mooncake [5], LMCache [6], and <code>llama.cpp</code> [17] optimize KV caching assuming a static per-node host memory budget. Firecracker [7] and REAP [8] pack serverless sandboxes independently of LLM KV management. Our Paper&nbsp;1 (<code>CoPack-Agents v0.0.1</code> [1]) introduced zero-swap sandbox reclamation and phase-aware KV eviction but kept host KV static; <code>v0.0.2</code> removes that static wall at the OS physical-memory layer via <code>mmap</code>/<code>munmap</code> slabs, shrink-before-grow <code>cgroup v2</code> conservation, tier-specialized eviction, proactive reaping with <code>POSIX_FADV_DONTNEED</code> exclusive spill, and selectable admission pacing.</p>

  <h2>8. Conclusion</h2>
  <p>Static host-RAM splits cannot simultaneously serve dense KV working sets and bursty agent sandboxes on unified-memory workstations. Across six live NVIDIA DGX Spark studies (E1&ndash;E6), <code>CoPack</code> (<code>v0.0.2</code>) enforces strict physical memory conservation (0 violations across 16 traces, 0 OOMs), breathes bidirectionally across 3.0&nbsp;&harr;&nbsp;17.0&nbsp;GiB in 4.2&nbsp;s, and&mdash;in a zero-confounder 60&nbsp;s real-SLO sweep with <code>POSIX_FADV_DONTNEED</code>&mdash;doubles closed-wave zero-error density (32&rarr;64), cuts <code>HIGH</code> p95 11.2&times;, uniquely meets both 15&nbsp;s User (9.61&nbsp;s) and 5&nbsp;s <code>HIGH</code> (2.63&nbsp;s) SLOs under overload, and cuts unmasked physical NVMe writes by <b>85.1%&ndash;94.7%</b>. Equally importantly, our transparent evaluation shows <i>when not to pace</i>&mdash;defaulting to unpaced Elastic RAM + native priority (<code>--max-inflight 0</code>) while offering engine-agnostic <code>--pacing-auto-engage</code> as an opt-in flag&mdash;and motivates natively slab-elastic primary KV allocators in future inference engines. Complete code, tests, figure scripts, and raw datasets: <a href="https://github.com/abhipatnala/copack-agents">https://github.com/abhipatnala/copack-agents</a>.</p>

  <h2>References</h2>
  <ol class="refs">
    <li>A. Patnala, S. S. Somarouthu, and R. Singh. CoPack-Agents: Zero-Swap Memory Reclamation and Phase-Aware KV Scheduling for Co-Located AI Agents. <i>arXiv:2612.35695</i>, 2026.</li>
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
    html = _inject_wbr(build_paper_html())
    out_pdf = PAPER_DIR / "main.pdf"
    with tempfile.TemporaryDirectory() as td:
        hp = Path(td) / "paper2.html"
        hp.write_text(html, encoding="utf-8")
        _chrome_print(chrome, hp, out_pdf)
    print(f"Built {out_pdf} ({out_pdf.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
