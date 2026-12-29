#!/usr/bin/env python3
"""Compile vector PDF figures (for pdflatex/Overleaf/arXiv) and two-column paper2/main.pdf.

Uses local Google Chrome headless printing to produce crisp vector PDFs with zero
LaTeX installation required, while keeping paper2/main.tex + paper2/figures/*.pdf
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
        w, h = (int(m.group(1)), int(m.group(2))) if m else (920, 350)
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
    font-size: 13.6pt;
    font-weight: 700;
    line-height: 1.24;
    color: #0F172A;
    margin: 0 0 6pt 0;
  }}
  .author {{
    font-size: 10.4pt;
    font-weight: 600;
    color: #1E293B;
    margin: 0;
  }}
  .affil {{
    font-size: 8.8pt;
    color: #475569;
    margin: 3pt 0 0 0;
  }}
  .columns {{
    column-count: 2;
    column-gap: 0.27in;
  }}
  .abstract {{
    margin: 0 0 9pt 0;
    padding: 0 0 7pt 0;
    border-bottom: 0.6pt solid #E2E8F0;
    font-size: 8.6pt;
    line-height: 1.28;
    break-inside: avoid;
  }}
  .abstract-title {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 8.8pt;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5pt;
    color: #0F172A;
    margin-bottom: 4pt;
  }}
  h2 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 10.0pt;
    font-weight: 700;
    color: #0F172A;
    margin: 9pt 0 3.8pt 0;
    break-after: avoid;
  }}
  h3 {{
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 9.0pt;
    font-weight: 700;
    color: #1E293B;
    margin: 7pt 0 2.4pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 5pt 0;
  }}
  ul, ol {{
    margin: 1.5pt 0 5.2pt 0;
    padding-left: 14pt;
  }}
  li {{
    margin-bottom: 2.3pt;
  }}
  code {{
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 7.75pt;
    color: #0F172A;
  }}
  .eq-block {{
    margin: 6pt 0;
    padding: 4pt 6pt;
    font-family: "Times New Roman", Times, serif;
    font-size: 8.8pt;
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
  .eq-num {{ font-size: 8.3pt; color: #334155; }}
  .span-all {{
    column-span: all;
    margin: 5.5pt 0 6.5pt 0;
    break-inside: avoid;
  }}
  .fig-box svg {{
    width: 93% !important;
    margin: 0 auto;
  }}
  .caption {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 7.9pt;
    line-height: 1.28;
    color: #334155;
    margin-top: 4pt;
    text-align: left;
  }}
  .caption b {{ color: #0F172A; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 6.9pt;
    margin: 3pt 0 4.5pt 0;
    break-inside: avoid;
  }}
  .tbl-wrap {{
    margin: 6pt 0 8pt 0;
    break-inside: avoid;
  }}
  .tbl-cap {{
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 7.9pt;
    color: #1E293B;
    margin-bottom: 3pt;
    text-align: left;
  }}
  th {{
    text-align: right;
    padding: 2.6pt 2.8pt;
    border-top: 1.2pt solid #0F172A;
    border-bottom: 0.75pt solid #475569;
    font-weight: 700;
    color: #0F172A;
    white-space: nowrap;
  }}
  th:first-child, td:first-child {{ text-align: left; }}
  td {{
    text-align: right;
    padding: 2.2pt 2.8pt;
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
    font-size: 6.8pt;
    color: #475569;
    margin-top: 2.5pt;
    text-align: left;
  }}
  .refs {{
    font-size: 7.2pt;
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
  <h1>Elastic Unified-Memory Co-Packing: Bidirectional KV&ndash;Sandbox Slab Swapping<br>and Lifecycle-Aware Admission for Local AI Agent Fleets</h1>
  <p class="author">Avinash Patnala</p>
  <p class="affil">Independent Researcher &nbsp;&middot;&nbsp; CoPack-Agents (<code>v0.0.2</code>) Technical Report</p>
</div>

<div class="columns">

  <div class="abstract">
    <div class="abstract-title">Abstract</div>
    Single-node unified-memory workstations such as NVIDIA DGX Spark (121&nbsp;GiB), AMD Strix Halo, and Apple Silicon eliminate discrete PCIe copy walls between CPU and GPU, making it practical to run a local open-weights LLM alongside hundreds of stateful AI agent sandboxes. Yet stock inference engines still carve host DRAM into a rigid, startup-pinned KV cache pool disconnected from co-located sandboxes. In our prior work (<code>CoPack-Agents v0.0.1</code> [1]), this static boundary caused KV hit rates to collapse from 70.1% to 28.7% at <i>N</i>&nbsp;=&nbsp;96 agents even while sandbox RAM sat under-utilized.<br><br>
    We present <code>CoPack-Agents v0.0.2</code>, a platform-agnostic elastic memory and admission system for single-node unified-memory hosts (TP=1). Four mechanisms close the static-KV gap without kernel patches or core <code>vLLM</code> forks: (1) an OS <code>mmap</code>/<code>munmap</code> elastic Tier-2 KV slab pool (<code>ElasticRAMSlabTierManager</code>) paired with a two-phase shrink-before-grow conservation protocol (<code>BudgetSHM</code>&nbsp;v2) that shifts physical memory bidirectionally between KV slabs and sandbox <code>cgroup v2</code> ceilings; (2) proactive <code>PHASE_CLOSED</code> KV reaping, lock-free dual-pinned slab compaction, and write-on-evict <code>ExclusiveDiskSpillStore</code> replacing inclusive write-through SSD mirroring; (3) tier-specialized eviction (<code>low_queue</code> on the Tier-1 DMA gateway, <code>auto_belady</code> on Tier-2), resolving an empirical <i>Two-Tier Policy Inversion</i> pathology that otherwise caused 142,223 Tier-1 evictions and a 1,010&nbsp;s thrash loop; and (4) an engine-agnostic OpenAI proxy (<code>copackd</code>) with an adaptive, smooth-WFQ <code>QueuePacingGate</code>, multimodal token estimation, and idle-TTL reaping.<br><br>
    Evaluated on a live NVIDIA DGX Spark (GB10, 121&nbsp;GiB unified RAM, zero swap) across strictly matched host pools, <code>v0.0.2</code> cuts physical NVMe reads by 92.1% at <i>N</i>&nbsp;=&nbsp;192 (105.1&nbsp;&rarr;&nbsp;8.3&nbsp;GiB), 99.3% under a 3-wave bidirectional burst (breathing 3.0&nbsp;&harr;&nbsp;17.0&nbsp;GiB in 4.2&nbsp;s, &minus;8.4% makespan), 97.7% on <code>Qwen2.5-32B-FP8</code> (0 vs. 13 static timeouts, 19.0&times; faster <code>HIGH</code> p50), and 82.7% at <i>N</i>&nbsp;=&nbsp;512 (the only system completing 512/512 with 0 errors vs. 15 stock and 109 static timeouts; 30.9&times; lower engine TTFT p50, 53.5&times; lower <code>HIGH</code> p50). On live multimodal <code>Qwen2.5-VL-7B</code> through <code>copackd</code> with zero client edits, <code>HIGH</code> alerts improve 31.0&times; p50 / 25.4&times; p95 while reaping 88/88 sessions and 128 VLM KV chunks.
  </div>

  <h2>1. Introduction</h2>
  <p>Local deployment of multi-agent AI fleets&mdash;combining coding workers, browser/GUI automation agents, document-analysis RAG sessions, stateless monitors, and latency-sensitive real-time alerts&mdash;is shifting onto high-memory unified-memory workstations such as NVIDIA DGX Spark (121&nbsp;GiB), AMD Ryzen AI Max (Strix Halo), and Apple Silicon Mac Studio. On these single-node machines (TP=1), the GPU and CPU draw from the same physical DRAM pool. A single operator runs one local frontier model (7B&ndash;32B or multimodal VLM) alongside dozens or hundreds of isolated agent sandboxes on the same host.</p>
  <p>In our prior work (<code>CoPack-Agents v0.0.1</code> [1]), we eliminated swap-induced kernel metadata exhaustion via zero-swap dirty-page freezing and introduced phase-aware KV eviction (<code>auto_belady</code>) plus Virtual Finish Time (VFT) scheduling inside <code>vLLM 0.35.0</code> [2]. However, that evaluation exposed a hard architectural wall: stock <code>vLLM</code> pins a single static CPU KV buffer (<code>cpu_bytes_to_use</code>) at startup. Once a fleet&rsquo;s live KV working set outgrew that static buffer at <i>N</i>&nbsp;=&nbsp;96 agents, KV hit rates collapsed from 70.1% to 28.7%, even when gigabytes of host DRAM sat idle inside the sandbox cgroup&mdash;and conversely, static KV-heavy splits starved concurrent sandbox bursts.</p>
  <p>Fixing that boundary on live unified-memory hardware requires solving four coupled systems problems:</p>
  <ol>
    <li><b>Physical reclamation vs. logical accounting:</b> Standard Python allocations rarely return freed arenas to the OS. Shifting RAM from KV cache to a zero-swap sandbox cgroup without OOM kills requires slab-granular <code>mmap</code>/<code>munmap</code> reclamation verified by a shrink-before-grow handshake.</li>
    <li><b>Two-Tier Policy Inversion:</b> Placing <code>auto_belady</code> on a small pinned Tier-1 DMA gateway backed by a larger Tier-2 DRAM slab pool triggers a re-promotion thrash loop (142,223 Tier-1 evictions, 139,966 of them active <code>PHASE_THINKING</code> blocks), nearly doubling makespan.</li>
    <li><b>Inclusive write-through NVMe amplification &amp; dead KV zombies:</b> Stock <code>vLLM</code>&rsquo;s <code>fs</code> tier mirrors every offloaded block to NVMe even when DRAM serves &gt;99% of hits, while exited agents&rsquo; KV blocks occupy DRAM slabs until overwritten by LRU.</li>
    <li><b>Unpaced concurrency &amp; multi-class starvation:</b> Submitting hundreds of turns straight into <code>vLLM</code> causes timeouts (15&ndash;109 timeouts at <i>N</i>&nbsp;=&nbsp;512 and 32B), whereas naive QoS pacing without smooth aging starves <code>BATCH</code> tails past 300&nbsp;s.</li>
  </ol>
  <p><code>CoPack-Agents v0.0.2</code> addresses all four problems in a platform-agnostic, zero-dependency Python package targeting single-node unified-memory systems (TP=1). We avoid vendor-only kernels (such as NVFP4), evaluate all five experiments (E1&ndash;E5) on live DGX Spark hardware under strictly matched host RAM pools, and report every honest trade-off alongside our wins.</p>

  <h2>2. Failure Modes of Multi-Tier Co-Location</h2>

  <h3>2.1 The Static Partition Trap</h3>
  <p>Inside a matched 24&nbsp;GiB host pool at <i>N</i>&nbsp;=&nbsp;192 (E1), every static split loses on at least one axis: a sandbox-heavy split (16&nbsp;GiB SB / 8&nbsp;GiB KV) keeps freezes low (236) but explodes physical NVMe reads to 233.3&nbsp;GiB (28.1&times; worse than elastic); a KV-heavy split (6&nbsp;GiB SB / 18&nbsp;GiB KV) suffers 588 freezes and the slowest makespan (615.2&nbsp;s); and a 50/50 split still reads 122.4&nbsp;GiB from NVMe at <i>N</i>&nbsp;=&nbsp;192 while collapsing with 13 timeouts (996&nbsp;GiB NVMe read) on 32B (E4a) and 109 timeouts at <i>N</i>&nbsp;=&nbsp;512 (E5b). Worse, real fleets shift phase over time between long-context LLM waves and sudden 14&ndash;18&nbsp;GiB sandbox bursts.</p>

  <h3>2.2 Two-Tier Policy Inversion (Empirical Discovery)</h3>
  <p>Our initial DGX Spark deployment placed a 1.5&nbsp;GiB Tier-1 CPU staging buffer running <code>auto_belady</code> above a 10.5&nbsp;GiB Tier-2 <code>ElasticSlabPool</code> also running <code>auto_belady</code> (same 24&nbsp;GiB pool, <i>N</i>&nbsp;=&nbsp;192). Unexpectedly, makespan nearly doubled from 549.6&nbsp;s (stock) to 1,009.7&nbsp;s, Tier-2 reads ballooned to 596.2&nbsp;GiB, and NVMe reads spiked to 262.4&nbsp;GiB.</p>
  <p>Inspecting Tier-1 eviction counters revealed 142,223 evictions&mdash;of which 139,966 (98.4%) were <code>PHASE_THINKING</code> blocks. Because <code>auto_belady</code> scores queued <code>THINKING</code> turns with large queue wait <i>W<sub>q</sub></i> as farther-in-future than short <code>ACTING</code> turns, a small Tier-1 gateway eagerly evicted <code>THINKING</code> blocks actively being staged for prefill to protect <code>ACTING</code> blocks already cached in Tier-2 DRAM, creating a self-sustaining re-promotion thrash loop.</p>
  <p><b>Fix (Tier-Specialized Eviction):</b> Tier-1 is a transient DMA gateway that must protect imminent <code>THINKING</code> blocks; Tier-2 is the retention cache that protects <code>ACTING</code> tool-execution contexts. Setting <code>COPACK_TIER1_POLICY_MODE=low_queue</code> (4.0&nbsp;GiB Tier-1 inside the same 24.0&nbsp;GiB pool) while retaining <code>auto_belady</code> on Tier-2 cut Tier-1 evictions by 74.3% (142.2k&nbsp;&rarr;&nbsp;36.6k), makespan by 42.0% (1,009.7&nbsp;&rarr;&nbsp;585.3&nbsp;s), and NVMe reads by 96.8% (262.4&nbsp;&rarr;&nbsp;8.3&nbsp;GiB), as shown in Fig.&nbsp;2(b).</p>

  <h3>2.3 Inclusive Write Amplification &amp; Unpaced Collapse</h3>
  <p>Stock <code>vLLM 0.35.0</code>&rsquo;s <code>fs</code> tier writes every offloaded block through to NVMe even when DRAM serves &gt;99% of hits (writing 48.56&nbsp;GiB in E2 Rung&nbsp;1 despite 20.5&nbsp;GiB of proactively reaped DRAM slabs). Meanwhile, unpaced submission at <i>N</i>&nbsp;=&nbsp;512 drives stock <code>vLLM</code> to 345.5&nbsp;s p95 TTFT, 634.7&nbsp;GiB NVMe reads, and 15 request timeouts.</p>

  <div class="span-all">
    <div class="fig-box">{fig1}</div>
    <div class="caption"><b>Figure 1:</b> Architecture of <code>CoPack-Agents v0.0.2</code> on single-node unified-memory hardware (TP=1). <code>copackd</code> enforces QoS pacing, smooth WFQ aging, and idle-TTL lifecycle tracking across engine adapters. <code>ElasticMemoryOrchestrator</code> enforces strict physical conservation (<i>M</i><sub>sb</sub>(<i>t</i>)&nbsp;+&nbsp;<i>M</i><sub>T1</sub>&nbsp;+&nbsp;<i>M</i><sub>T2,alloc</sub>(<i>t</i>)&nbsp;&le;&nbsp;<i>M</i><sub>total</sub>) via two-phase shrink-before-grow handshakes over <code>BudgetSHM</code>&nbsp;v2, while <code>vLLM</code> runs tier-specialized eviction (<code>low_queue</code> on Tier-1, <code>auto_belady</code> + proactive reap + exclusive disk spill on Tier-2).</div>
  </div>

  <h2>3. Design of CoPack-Agents (<code>v0.0.2</code>)</h2>

  <h3>3.1 Elastic <code>mmap</code>/<code>munmap</code> Slabs &amp; Two-Phase Conservation</h3>
  <p><code>ElasticRAMSlabTierManager</code> implements <code>vLLM 0.35.0</code>&rsquo;s out-of-tree <code>SecondaryTierManager</code> atop <code>ElasticSlabPool</code>, allocating anonymous OS <code>mmap</code> slabs aligned to each model&rsquo;s exact 256-token KV chunk size (7&nbsp;MiB chunks in 256&nbsp;MiB slabs for 7B FP8; 32&nbsp;MiB chunks in 512&nbsp;MiB slabs for 32B FP8 = 16/16 exact slots, 100% packing; 14&nbsp;MiB for <code>Qwen2.5-VL-7B</code> BF16). Releasing a slab invokes <code>mm.close()</code> &rarr; kernel <code>munmap()</code>, immediately dropping <code>vLLM</code>&rsquo;s physical OS RSS.</p>
  <p>Concurrent I/O workers synchronize safely via per-slot reference pins (<code>slot_pins</code>), slab-level <code>in_flight</code> counters, duplicate-put deduplication (<code>_inflight_puts</code>), and a <code>draining</code> gate. Before unmapping a victim slab, the pool drains active copies and evacuates high-value survivor chunks into non-draining slabs (or spills to disk on urgent shrinks).</p>
  <p>The coordinator and <code>vLLM</code> exchange resize handshakes over <code>BudgetSHM</code>&nbsp;v2, a 256&nbsp;B shared-memory segment split into two 128&nbsp;B seqlock cache lines: Line&nbsp;0 holds coordinator targets (<code>req_seq</code>, <code>target_kv_bytes</code>, 64-bit <code>slab_size_bytes</code>, <code>urgent</code>) and Line&nbsp;1 holds KV acknowledgments (<code>ack_seq</code>, <code>acked_kv_bytes</code>, physical <code>allocated_kv_bytes</code>, <code>used_kv_bytes</code>, <code>active_slabs</code>, and <code>kv_pid</code> enforcing TP=1 ownership). Every shift preserves strict physical conservation:</p>

  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body"><i>M</i><sub>sb</sub>(<i>t</i>) &nbsp;+&nbsp; <i>M</i><sub>T1</sub> &nbsp;+&nbsp; <i>M</i><sub>T2,alloc</sub>(<i>t</i>) &nbsp;&le;&nbsp; <i>M</i><sub>total</sub> &emsp; &forall;<i>t</i></div>
      <div class="eq-num">(1)</div>
    </div>
  </div>

  <ul>
    <li><b>Sandbox &rarr; KV:</b> <code>pre_shrink_hook</code> freezes <code>IDLE</code> sandboxes and verifies kernel acceptance of the tightened <code>cgroup.memory.max</code> before publishing <i>M</i><sub>T2</sub>&nbsp;+&nbsp;&Delta; to <code>BudgetSHM</code>.</li>
    <li><b>KV &rarr; Sandbox:</b> Publishes <i>M</i><sub>T2</sub>&nbsp;&minus;&nbsp;&Delta; and waits until <code>BudgetSHM</code> confirms <i>both</i> <code>acked_kv_bytes</code>&nbsp;&le;&nbsp;<i>M</i><sub>T2</sub>&nbsp;&minus;&nbsp;&Delta; and physical <code>allocated_kv_bytes</code>&nbsp;&le;&nbsp;<i>M</i><sub>T2</sub>&nbsp;&minus;&nbsp;&Delta; before raising <code>memory.max</code>; on timeout it rolls back cleanly (<code>abort_kv_timeout</code>).</li>
  </ul>
  <p>Proportional multi-slab control sizes &Delta;&nbsp;&isin;&nbsp;[1, <code>max_step_slabs</code>] from queued admitter demand (<code>waiting_admitters</code>&nbsp;&times;&nbsp;<i>r&#770;</i><sub>sb</sub>), bypassing cooldown on urgent bursts. To prevent clean reclaimable page cache from inflating apparent sandbox usage, <code>CgroupV2Controller</code> computes effective working memory from <code>memory.stat</code>:</p>

  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body"><i>M</i><sub>eff</sub> &nbsp;=&nbsp; max(&thinsp;0,&nbsp; <code>memory.current</code> &minus; <code>inactive_file</code>&thinsp;)</div>
      <div class="eq-num">(2)</div>
    </div>
  </div>

  <p>and decouples Tier-2 DRAM pressure from GPU HBM occupancy whenever a live Tier-2 peer is attached.</p>

  <h3>3.2 Proactive Reaping, Compaction &amp; Exclusive Spill</h3>
  <p><code>PhaseAwareCachePolicy</code> maintains an <i>O</i>(<i>k</i><sub>agent</sub>) inverted index (<code>_agent_to_keys</code>) and bounded <code>_closed_history</code>. Every 0.25&nbsp;s, the pool watcher checks <code>PhaseMapSHM</code>&rsquo;s sequence number in ~20&nbsp;ns (active even in standalone <code>copackd</code> mode without <code>BudgetSHM</code>):</p>
  <ol>
    <li><b>Proactive Reap:</b> Immediately purges exclusive chunks owned by <code>PHASE_CLOSED</code> agents while preserving <code>PHASE_SHARED</code> blocks owned by surviving agents.</li>
    <li><b>Lock-Free Dual-Pinned Compaction:</b> Relocates live chunks out of sparse slabs (&lt;50% full) via dual-pinned slots outside the global lock during <code>memcpy</code>, then immediately <code>munmap()</code>s emptied slabs.</li>
    <li><b>Exclusive Write-on-Evict Spill (<code>ExclusiveDiskSpillStore</code>):</b> Replaces vLLM&rsquo;s inclusive <code>fs</code> tier. Writes occur strictly on live DRAM eviction (zero write-amp for DRAM hits or closed chunks), using monotonic per-write generation filenames (<code>&lt;hash&gt;.&lt;gen&gt;.kv</code>), exact length checks, a bounded 256&nbsp;MiB pending-RAM cap, normalized <code>PHASE_SHARED</code> owner preservation, and startup/exit orphan sweeping.</li>
  </ol>

  <h3>3.3 Smooth WFQ <code>QueuePacingGate</code> &amp; <code>copackd</code></h3>
  <p><code>QueuePacingGate</code> bounds active concurrency to <i>C</i>(<i>t</i>) (with optional TCP Vegas [11] latency adaptation) while reserving <i>R</i><sub>high</sub> dedicated slots for <code>QOS_HIGH</code>. Non-<code>HIGH</code> waiters dispatch by descending smooth wait credit <i>c<sub>i</sub></i>(<i>t</i>):</p>

  <div class="eq-block">
    <div class="eq-row">
      <div class="eq-body">
        <i>c<sub>i</sub></i>(<i>t</i>) = <i>w<sub>i</sub></i> + <i>W</i><sub>warm</sub> (warm <code>NORMAL</code>) &nbsp;|&nbsp; max(0, <i>w<sub>i</sub></i> &minus; <i>W</i><sub>cold</sub>) (cold <code>NORMAL</code>) &nbsp;|&nbsp; max(0, <i>w<sub>i</sub></i> &minus; <i>W</i><sub>batch</sub>) (<code>BATCH</code>)
      </div>
      <div class="eq-num">(3)</div>
    </div>
  </div>

  <p>This eliminates discontinuous timeout-cliff priority jumps while exposing <code>batch_max_wait_s</code> as an explicit fairness-vs-spill knob. Slot leases use <code>BaseException</code>-safe cleanup so cancellations cannot leak capacity.</p>
  <p><code>copackd</code> wraps this gate in a zero-client-change OpenAI HTTP/SSE proxy featuring: (1) incremental base64-stripped multimodal token estimation (85 low / 765 high ViT tile tokens) avoiding 100&times;&ndash;500&times; screenshot SRPF distortion; (2) rolling-prefix <code>warm</code> detection for GUI vs. multi-turn RAG sessions; (3) automatic <code>idle_close_ttl_s</code> reaping for stateless API agents; and (4) pluggable engine adapters (<code>VLLMAdapter</code> injecting <code>kv_transfer_params.agent_id</code>, <code>SGLangAdapter</code>, <code>LlamaCppAdapter</code>) plus <code>PortablePosixDriver</code> (kernel child-tree RSS via <code>/proc</code> on Linux or zero-subprocess <code>libSystem.proc_listchildpids</code> on macOS).</p>

  <h2>4. Evaluation Setup</h2>
  <p>All experiments run on a live <b>NVIDIA DGX Spark</b> (GB10 Blackwell, 121&nbsp;GiB unified LPDDR5X, 0&nbsp;B swap, 20 ARM64 Grace cores, Ubuntu Linux, <code>cgroup v2</code>) serving Docker <code>vllm/vllm-openai:v0.35.0</code> (TP=1, <code>--enable-prefix-caching</code>, <code>--enforce-eager</code>). All 62/62 unit and hardening tests pass natively on Spark ARM64 (12.0&nbsp;s). Every comparison enforces: (1) strictly matched total host RAM pools (<i>M</i><sub>sb</sub>&nbsp;+&nbsp;<i>M</i><sub>T1</sub>&nbsp;+&nbsp;<i>M</i><sub>T2</sub>); (2) exact physical NVMe telemetry resolved via <code>findmnt</code> + <code>/sys/block/dm-2/stat</code>; (3) separate reporting of <code>engine_ttft</code>, <code>gate_wait</code>, and <code>user_ttft</code> across <code>HIGH</code> (10%), <code>NORMAL</code> (70%), and <code>BATCH</code> (20%) classes; and (4) clean container + <code>/dev/shm</code> + NVMe resets between runs.</p>

  <h2>5. Experimental Results (E1&ndash;E5)</h2>

  <h3>5.1 E1: Matched 24 GiB Static vs. Elastic A/B (<i>N</i>&nbsp;=&nbsp;192)</h3>
  <p>Table&nbsp;1 and Fig.&nbsp;2 compare six matched 24.0&nbsp;GiB configurations on <code>Qwen2.5-Coder-7B-Instruct</code> FP8 (<code>--gpu-memory-utilization 0.16</code>, 858 turns, 24.66&nbsp;GiB nominal sandbox RAM, <code>seed=42</code>; all 6 runs 192/192 verified, 0 errors, 0 OOMs). Relative to stock <code>vLLM</code>, <code>M2+M3 Full</code> cuts physical NVMe reads by <b>92.1%</b> (105.1&nbsp;&rarr;&nbsp;8.3&nbsp;GiB), NVMe writes by <b>35.1%</b> (42.3&nbsp;&rarr;&nbsp;27.4&nbsp;GiB), engine TTFT p50/p95 by <b>11.8&times;/7.4&times;</b> (20.5/80.4&nbsp;&rarr;&nbsp;1.7/10.8&nbsp;s), and <code>HIGH</code> QoS p50/p95 by <b>12.0&times;/10.6&times;</b> (20.5/83.8&nbsp;&rarr;&nbsp;1.7/7.9&nbsp;s), reaping 4,064 closed chunks, freeing 47 slabs (11.75&nbsp;GiB), achieving 99.96% spill hit efficiency (2,251/2,252), and leaving 0&nbsp;B on disk. Honest trade-off: stock <code>vLLM</code> finishes 6.5% faster (549.6 vs. 585.3&nbsp;s) because it skips Tier-1&harr;Tier-2 DRAM copies while local NVMe is uncontended, whereas <code>M2+M3 Full</code> beats every static CoPack split on makespan (585.3 vs. 597.0&ndash;615.2&nbsp;s) and cuts NVMe reads 92.3%&ndash;96.4%.</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 1 (E1):</b> Strictly matched 24.0&nbsp;GiB host pool at <i>N</i>&nbsp;=&nbsp;192 (858 turns, <code>Qwen2.5-Coder-7B</code> FP8, 192/192 verified, 0 errors, 0 OOMs across all rows).</div>
      <table>
        <thead>
          <tr>
            <th>Condition (24.0 GiB matched)</th>
            <th>Makespan</th>
            <th>Eng p50 / p95</th>
            <th>User p50 / p95</th>
            <th>HIGH p50 / p95</th>
            <th>BATCH p95</th>
            <th>NVMe R / W</th>
            <th>T2 Read</th>
            <th>Freezes</th>
            <th>Shifts</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Stock <code>vLLM</code> (12G SB / 12G T1 + <code>fs</code>)</td><td><b>549.6 s</b></td><td>20.5 / 80.4 s</td><td>20.5 / 80.4 s</td><td>20.5 / 83.8 s</td><td><b>77.6 s</b></td><td>105.1 / 42.3 GiB</td><td>0.0 GiB</td><td>477</td><td>0</td></tr>
          <tr><td>Static 50/50 (12G SB / 4G+8G + <code>fs</code>)</td><td>599.6 s</td><td>4.6 / 26.1 s</td><td>14.9 / 94.4 s</td><td>2.1 / 4.4 s</td><td>108.3 s</td><td>122.4 / 40.7 GiB</td><td>151.1 GiB</td><td>356</td><td>0</td></tr>
          <tr><td>Static KV-Hvy (6G SB / 4G+14G + <code>fs</code>)</td><td>615.2 s</td><td>4.7 / 21.8 s</td><td>14.1 / 91.5 s</td><td>2.0 / <b>4.3 s</b></td><td>112.2 s</td><td>107.7 / 45.3 GiB</td><td>217.1 GiB</td><td>588</td><td>0</td></tr>
          <tr><td>Static SB-Hvy (16G SB / 4G+4G + <code>fs</code>)</td><td>597.0 s</td><td>4.3 / 23.1 s</td><td>13.3 / 90.7 s</td><td>1.9 / 4.4 s</td><td>105.2 s</td><td>233.3 / 39.8 GiB</td><td>72.0 GiB</td><td><b>236</b></td><td>0</td></tr>
          <tr><td>M2 Elastic (<code>step=1</code>, lazy, <code>fs</code>, unpaced)</td><td>590.5 s</td><td>8.3 / 102.7 s</td><td><b>8.3</b> / 102.7 s</td><td>2.6 / 5.0 s</td><td>252.1 s</td><td>26.0 / 47.9 GiB</td><td>206.3 GiB</td><td>621</td><td>32</td></tr>
          <tr class="hl"><td>M2+M3 Full (Hardened <code>v0.0.2</code>)</td><td>585.3 s</td><td><b>1.7 / 10.8 s</b></td><td>20.9 / 93.8 s</td><td><b>1.7</b> / 7.9 s</td><td>111.7 s</td><td><b>8.3 / 27.4 GiB</b></td><td>213.9 GiB</td><td>676</td><td><b>9</b></td></tr>
        </tbody>
      </table>
    </div>
    <div class="fig-box">{fig2}</div>
    <div class="caption"><b>Figure 2:</b> Experiment E1 (<i>N</i>&nbsp;=&nbsp;192, matched 24.0&nbsp;GiB pool) and empirical proof of Two-Tier Policy Inversion. (a) Full M2+M3 cuts physical NVMe reads by 92.1% vs. stock <code>vLLM</code> and 96.4% vs. static SB-heavy. (b) Running <code>auto_belady</code> on a 1.5&nbsp;GiB Tier-1 staging buffer triggered 142.2k evictions (140k <code>PHASE_THINKING</code>) and a 1,010&nbsp;s thrash loop; tier-specialized <code>low_queue</code> resolves it cleanly.</div>
  </div>

  <h3>5.2 E2: Single-Factor M3 Ablation Ladder</h3>
  <p>Table&nbsp;2 and Fig.&nbsp;3 add one M3 mechanism per rung from R0 to R5 on the identical <i>N</i>&nbsp;=&nbsp;192 workload (all 6 rungs 0 errors). Each mechanism yields a distinct causal signature: (1) <b>Proactive Reap + Compact (R0&rarr;R1)</b> reaps 4,349 closed chunks and frees 82 slabs (20.5&nbsp;GiB), yet inclusive <code>fs</code> still writes 48.6&nbsp;GiB to SSD; (2) <b>Exclusive Spill (R1&rarr;R2)</b> slashes NVMe writes <b>&minus;71.0%</b> (48.6&nbsp;&rarr;&nbsp;14.1&nbsp;GiB) and reads <b>&minus;64.7%</b> (24.4&nbsp;&rarr;&nbsp;8.6&nbsp;GiB) at 100% hit rate; (3) <b>Proportional Steps (R2&rarr;R3)</b> cuts shifts <b>3.6&times;</b> (32&nbsp;&rarr;&nbsp;9) and lifts warm KV speedup to 13.72&times;; (4) <b>QueuePacingGate unaged (R3&rarr;R4)</b> slashes engine TTFT p50/p95 <b>5.6&times;/9.2&times;</b> and hits <b>0 evictions / 0 KV spills</b> (3.2/5.1&nbsp;GiB total NVMe I/O: &minus;97% read / &minus;88% write vs. stock), but starves <code>BATCH</code> p95 to 313.3&nbsp;s; and (5) <b>Smooth WFQ Aging (R4&rarr;R5)</b> cuts <code>BATCH</code> p95 <b>&minus;64.3%</b> (313.3&nbsp;&rarr;&nbsp;111.7&nbsp;s) and achieves the fastest makespan (585.3&nbsp;s), trading 0 spills for 2,252 exclusive spills (99.96% hit).</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 2 (E2):</b> Six-rung single-factor M3 ablation ladder (<i>N</i>&nbsp;=&nbsp;192, matched 24.0&nbsp;GiB pool, 192/192 verified, 0 errors across all rungs).</div>
      <table>
        <thead>
          <tr>
            <th>Ablation Rung</th>
            <th>Makespan</th>
            <th>Eng p50 / p95</th>
            <th>HIGH p50 / p95</th>
            <th>BATCH p95</th>
            <th>NVMe R / W</th>
            <th>T2 Evict / Spill</th>
            <th>Reap / Slabs</th>
            <th>Shifts</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>R0: M2 Elastic (<code>step=1</code>, lazy, <code>fs</code>)</td><td>590.5 s</td><td>8.31 / 102.8 s</td><td>2.56 / 4.99 s</td><td>252.1 s</td><td>26.0 / 47.9 GiB</td><td>&mdash; / <code>fs</code></td><td>0 / 0</td><td>32</td></tr>
          <tr><td>R1: +Proactive Reap &amp; Compact</td><td>625.6 s</td><td>10.50 / 84.9 s</td><td>2.42 / 5.23 s</td><td>263.4 s</td><td>24.4 / 48.6 GiB</td><td>331 / <code>fs</code></td><td>4,349 / 82</td><td>32</td></tr>
          <tr><td>R2: +Exclusive Spill (no <code>fs</code>)</td><td>605.2 s</td><td>9.24 / 93.0 s</td><td>1.79 / <b>3.85 s</b></td><td>251.9 s</td><td>8.6 / 14.1 GiB</td><td>417 / 411 (100%)</td><td>4,480 / 78</td><td>32</td></tr>
          <tr><td>R3: +Proportional Steps (<code>max=8</code>)</td><td>592.1 s</td><td>8.01 / 87.1 s</td><td>2.08 / 4.13 s</td><td>246.7 s</td><td>7.7 / 12.5 GiB</td><td>361 / 358 (93%)</td><td>4,126 / 74</td><td><b>9</b></td></tr>
          <tr><td>R4: +QueuePacingGate (unaged)</td><td>614.6 s</td><td><b>1.44 / 9.4 s</b></td><td><b>1.38</b> / 4.93 s</td><td>313.3 s</td><td><b>3.2 / 5.1 GiB</b></td><td><b>0 / 0</b></td><td>5,004 / <b>90</b></td><td><b>9</b></td></tr>
          <tr class="hl"><td>R5: +Smooth WFQ Aging (<code>Full</code>)</td><td><b>585.3 s</b></td><td>1.73 / 10.8 s</td><td>1.70 / 7.91 s</td><td><b>111.7 s</b></td><td>8.3 / 27.4 GiB</td><td>2,340 / 2,252 (99.96%)</td><td>4,064 / 47</td><td><b>9</b></td></tr>
        </tbody>
      </table>
    </div>
    <div class="fig-box">{fig3}</div>
    <div class="caption"><b>Figure 3:</b> Experiment E2 single-factor causal ablation ladder across R0&ndash;R5. (a) Exclusive spill (R1&rarr;R2) eliminates write-through duplication (&minus;71.0% NVMe writes), proportional control (R3) cuts shifts 3.6&times;, and pacing (R4) reaches zero evictions and zero KV spills. (b) Unaged pacing starves <code>BATCH</code> to 313.3&nbsp;s, whereas smooth WFQ aging (R5) cuts <code>BATCH</code> p95 by 64.3% and achieves the fastest makespan (585.3&nbsp;s).</div>
  </div>

  <h3>5.3 E3: Live 3-Wave Bidirectional Phase-Shift Burst</h3>
  <p>Experiment E3 drives true bidirectional RAM breathing inside a matched 24.0&nbsp;GiB pool (4&nbsp;GiB T1 + 20&nbsp;GiB shared, init 12&nbsp;GiB SB / 8&nbsp;GiB T2, min SB 3&nbsp;GiB): Wave&nbsp;1 launches 56 long-context LLM agents (48 close at wave end, 8 remain hot); Wave&nbsp;2 triggers a sudden burst of 80 concurrent real 180&nbsp;MiB AST/<code>pytest</code> sandboxes (~14.4&nbsp;GiB anonymous RSS) alongside the 8 hot LLM survivors; Wave&nbsp;3 returns to 56 new long-context LLM agents.</p>
  <p>As shown in Fig.&nbsp;4 (all 3 runs 0 errors, 0 OOMs), <code>M2+M3 Full</code> breathes smoothly across the entire <b>3.0&nbsp;&harr;&nbsp;17.0&nbsp;GiB</b> range: expanding KV to 17.0&nbsp;GiB in Wave&nbsp;1 (<code>vLLM</code> OS RSS 6.5&nbsp;&rarr;&nbsp;23.8&nbsp;GiB), proactively reaping closed Wave-1 KV and swinging <code>sb_cap</code> from 3.0&nbsp;&rarr;&nbsp;17.0&nbsp;GiB in <b>4.2 seconds</b> (7 proportional steps, 2 live survivor <code>hot_evacuations</code> with 0 misses, 1 safe <code>abort_kv_timeout</code> rollback when hitting pinned chunks; OS RSS dropping to 12.3&nbsp;GiB), and breathing right back to 17.0&nbsp;GiB KV in Wave&nbsp;3 (12 SB&rarr;KV and 7 KV&rarr;SB shifts; 4,037 reaped; 112 slabs / 28&nbsp;GiB <code>munmap()</code>&rsquo;d). Against <code>static_50_50</code>, <code>M2+M3 Full</code> wins every metric simultaneously: <b>&minus;8.4% makespan</b> (369.2&nbsp;&rarr;&nbsp;338.3&nbsp;s), <b>&minus;99.3% NVMe reads</b> (75.6&nbsp;&rarr;&nbsp;0.53&nbsp;GiB), <b>&minus;85.8% NVMe writes</b> (41.1&nbsp;&rarr;&nbsp;5.82&nbsp;GiB), and <b>5.1&times;/7.7&times; lower W1/W3 TTFT p50</b> (36.3/32.5&nbsp;&rarr;&nbsp;7.15/4.20&nbsp;s). Against <code>M2 Elastic</code> (<code>step=1</code>, which only clawed back 13 slabs to 12.0&nbsp;GiB SB during Wave&nbsp;2), it cuts Wave-2 freezes by <b>38.6%</b> (44&nbsp;&rarr;&nbsp;27) and Wave-2 wake p50 by <b>35.4%</b> (1.19&nbsp;&rarr;&nbsp;0.77&nbsp;s).</p>

  <div class="span-all">
    <div class="fig-box">{fig4}</div>
    <div class="caption"><b>Figure 4:</b> Experiment E3 live 3-wave bidirectional KV&harr;Sandbox breathing on DGX Spark (24.0&nbsp;GiB matched pool). (a) Sub-second trace of <code>M2+M3 Full</code> showing full-range 3.0&nbsp;&harr;&nbsp;17.0&nbsp;GiB swings in both directions and measured <code>vLLM</code> OS RSS dropping in lockstep with slab <code>munmap()</code>. (b) Outcome comparison across all three conditions.</div>
  </div>

  <h3>5.4 E4: Generality Beyond 7B Coding (32B FP8 &amp; Multimodal VLM)</h3>
  <p><b>E4a (<code>RedHatAI/Qwen2.5-32B-Instruct-FP8-dynamic</code>, 64 layers, 32&nbsp;MiB KV chunks):</b> At 4.6&times; larger KV per token than 7B, just <i>N</i>&nbsp;=&nbsp;64 agents (270 turns) generate ~47&nbsp;GiB of KV inside a matched 32.0&nbsp;GiB host pool while sandboxes peak at only 8.45&nbsp;GiB. As Table&nbsp;3 and Fig.&nbsp;5(a) show, stock <code>vLLM</code> thrashes 262.9&nbsp;GiB of NVMe reads (1.00&times; warm speedup, 136.5&nbsp;s <code>HIGH</code> p50), and static 50/50 fails with <b>13 timeouts</b> (51/64 verified, 996.1&nbsp;GiB NVMe reads). <code>M2+M3 Full</code> (512&nbsp;MiB slabs = 16 exact 32&nbsp;MiB slots) expands Tier-2 to 24&nbsp;GiB (13 SB&rarr;KV / 2 KV&rarr;SB shifts), serves <b>2.87&nbsp;TiB</b> from Tier-2 DRAM (91,544 hits, 0 misses), frees 65 slabs (32.5&nbsp;GiB), finishes <b>64/64 with 0 errors</b>, cuts NVMe reads <b>&minus;97.7%</b> vs. stock (262.9&nbsp;&rarr;&nbsp;6.17&nbsp;GiB), cuts engine p50 <b>5.4&times;</b> (134.3&nbsp;&rarr;&nbsp;24.9&nbsp;s), and cuts <code>HIGH</code> p50/p95 <b>19.0&times;/6.6&times;</b> (136.5/254.8&nbsp;&rarr;&nbsp;7.17/38.6&nbsp;s), trading +11.3% makespan (1,765.4 vs. 1,585.8&nbsp;s) for the 2.87&nbsp;TiB DRAM copy traffic and <code>max_inflight=32</code> pacing.</p>
  <p><b>E4b (<code>Qwen/Qwen2.5-VL-7B-Instruct</code> Multimodal Fleet via <code>copackd</code>):</b> Serving 88 non-coding agents (12 GUI browser agents with live 224&times;224 PNG base64 screenshots, 24 multi-turn RAG analysts, 16 stateless API monitors, 12 <code>HIGH</code> alerts, 24 <code>BATCH</code> archive jobs) over standard OpenAI HTTP with zero client edits, <code>copackd_full</code> cuts <code>HIGH</code> p50/p95 by <b>31.0&times;/25.4&times;</b> (32.47/33.52&nbsp;&rarr;&nbsp;1.05/1.32&nbsp;s), closes 88/88 sessions via explicit DELETE and <code>idle_close_ttl_s=4s</code> (0 active after TTL), promotes 24 aged <code>BATCH</code> requests, and proactively reaps 128 VLM KV chunks (7 slabs / 1.75&nbsp;GiB <code>munmap()</code>&rsquo;d) in standalone mode without <code>BudgetSHM</code> (Fig.&nbsp;5(b)).</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 3 (E4):</b> Generality across <code>Qwen2.5-32B-FP8</code> (E4a, <i>N</i>&nbsp;=&nbsp;64, 32.0&nbsp;GiB matched pool, 512&nbsp;MiB slabs) and live multimodal <code>Qwen2.5-VL-7B</code> via <code>copackd</code> (E4b, 88 agents, 20&nbsp;GiB KV pool, 0 client changes).</div>
      <table>
        <thead>
          <tr>
            <th>Suite &amp; Condition</th>
            <th>OK / Err</th>
            <th>Makespan</th>
            <th>Eng p50 / p95</th>
            <th>HIGH p50 / p95</th>
            <th>NVMe R / W</th>
            <th>Shifts</th>
            <th>Reaped / Slabs Freed</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>E4a 32B: Stock <code>vLLM</code> (16G/16G + <code>fs</code>)</td><td>64/64 (0)</td><td><b>1,585.8 s</b></td><td>134.3 / 240.0 s</td><td>136.5 / 254.8 s</td><td>262.9 / 53.9 GiB</td><td>0 / 0</td><td>0 / 0</td></tr>
          <tr class="warn"><td>E4a 32B: Static 50/50 (16G/4G+12G + <code>fs</code>)</td><td>51/64 (<b>13</b>)</td><td>1,980.7 s</td><td>120.9 / 240.7 s</td><td>6.6 / 15.9 s</td><td>996.1 / 46.4 GiB</td><td>0 / 0</td><td>0 / 0</td></tr>
          <tr class="hl"><td>E4a 32B: M2+M3 Full (512 MiB slabs)</td><td><b>64/64 (0)</b></td><td>1,765.4 s</td><td><b>24.9 / 113.4 s</b></td><td><b>7.2 / 38.6 s</b></td><td><b>6.2 / 39.7 GiB</b></td><td><b>13 / 2</b></td><td><b>1,484 / 65 (32.5 GiB)</b></td></tr>
          <tr class="sep"><td>E4b VLM: <code>direct_vllm</code> (Stock FCFS, 20G)</td><td>88/88 (0)</td><td><b>52.8 s</b></td><td>&mdash;</td><td>32.5 / 33.5 s</td><td>&mdash;</td><td>&mdash;</td><td>0 / 0</td></tr>
          <tr class="hl"><td>E4b VLM: <code>copackd_full</code> (Standalone)</td><td><b>88/88 (0)</b></td><td>61.8 s<sup>&dagger;</sup></td><td>&mdash;</td><td><b>1.05 / 1.32 s</b></td><td>&mdash;</td><td>&mdash;</td><td><b>128 / 7 (1.75 GiB)</b></td></tr>
        </tbody>
      </table>
      <div class="tbl-note"><sup>&dagger;</sup>Includes 4.5&nbsp;s post-run wait confirming <code>idle_close_ttl_s=4.0</code> reaps all 16 stateless API monitors (88/88 closed, 0 active after TTL).</div>
    </div>
    <div class="fig-box">{fig5}</div>
    <div class="caption"><b>Figure 5:</b> Experiment E4 generality beyond 7B coding. (a) On <code>Qwen2.5-32B-FP8</code> (<i>N</i>&nbsp;=&nbsp;64, 32&nbsp;GiB pool), <code>M2+M3 Full</code> eliminates Static 50/50&rsquo;s 13 timeouts and 996&nbsp;GiB NVMe thrash, cutting NVMe reads &minus;97.7% vs. stock and <code>HIGH</code> p50 by 19.0&times;. (b) On live multimodal <code>Qwen2.5-VL-7B</code> via <code>copackd</code>, <code>HIGH</code> alerts improve 31.0&times; p50 / 25.4&times; p95 while reaping 88/88 sessions and 128 VLM KV chunks.</div>
  </div>

  <h3>5.5 E5: Open-Loop Poisson Steady State &amp; <i>N</i>&nbsp;=&nbsp;512 Showdown</h3>
  <p><b>E5a (Open-Loop Poisson, <i>N</i>&nbsp;=&nbsp;256 @ 0.5&nbsp;agents/s, 32.0&nbsp;GiB pool):</b> Across an 8.5-minute continuous arrival stream (1,162 turns storing ~50&nbsp;GiB total KV), proactive reaping + compaction continuously recycled 103 slabs (25.75&nbsp;GiB cumulative, 6,031 chunks reaped), bounding live Tier-2 usage below 13.6&nbsp;GiB with <b>zero memory drift, 0 evictions, and 0 KV spills</b>. Physical NVMe writes plunged <b>&minus;94.5%</b> (51.14&nbsp;&rarr;&nbsp;2.83&nbsp;GiB) and NVMe reads <b>&minus;76.8%</b> (4.13&nbsp;&rarr;&nbsp;0.96&nbsp;GiB), while tightening <code>HIGH</code> p95 <b>2.3&times;</b> (7.37&nbsp;&rarr;&nbsp;3.22&nbsp;s) and <code>NORMAL</code> p95 by <b>25.1%</b> (7.61&nbsp;&rarr;&nbsp;5.69&nbsp;s) (Table&nbsp;4, Fig.&nbsp;6(a)).</p>
  <p><b>E5b (<i>N</i>&nbsp;=&nbsp;512 Showdown, 48.0&nbsp;GiB matched pool, 2,352 turns, 66.3&nbsp;GiB nominal SB RAM):</b> Both baselines break: stock <code>vLLM</code> suffers <b>15 timeouts</b> (500/512) and 634.7&nbsp;GiB NVMe reads, while static 50/50 suffers <b>109 timeouts</b> (403/512, 1,863/2,352 turns). <b>Only <code>M2+M3 Full</code> completes 512/512 and 2,352/2,352 turns (100%, 0 errors, 0 OOMs, 0 KV misses)</b>, executing 14 SB&rarr;KV and 7 KV&rarr;SB bidirectional shifts (visibly stepping <code>vLLM</code> OS RSS down 45.7&nbsp;&rarr;&nbsp;42.6&nbsp;GiB in 0.5&nbsp;GiB increments mid-run), serving 526.2&nbsp;GiB from Tier-2 DRAM, reaping 13,509 chunks, freeing 203 slabs (50.75&nbsp;GiB), cutting engine TTFT p50/p95 <b>30.9&times;/12.4&times;</b> (93.4/345.5&nbsp;&rarr;&nbsp;3.0/28.0&nbsp;s), cutting <code>HIGH</code> p50/p95 <b>53.5&times;/18.5&times;</b> (93.2/353.2&nbsp;&rarr;&nbsp;1.7/19.1&nbsp;s), and cutting NVMe reads <b>&minus;82.7%</b> (634.7&nbsp;&rarr;&nbsp;109.8&nbsp;GiB) with 96.2% exclusive spill hit rate and 0&nbsp;B left on disk (Fig.&nbsp;6(b)).</p>

  <div class="span-all">
    <div class="tbl-wrap">
      <div class="tbl-cap"><b>Table 4 (E5):</b> Open-loop Poisson steady state (E5a, <i>N</i>&nbsp;=&nbsp;256 @ 0.5/s, 32&nbsp;GiB pool) and high-density <i>N</i>&nbsp;=&nbsp;512 matched 48.0&nbsp;GiB showdown (E5b, 2,352 turns).</div>
      <table>
        <thead>
          <tr>
            <th>Suite &amp; Condition</th>
            <th>OK / Err</th>
            <th>Makespan</th>
            <th>Eng p50 / p95</th>
            <th>HIGH p50 / p95</th>
            <th>NVMe R / W</th>
            <th>Shifts</th>
            <th>Reaped / Slabs Freed</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>E5a Pois: Stock <code>vLLM</code> (16G/16G + <code>fs</code>)</td><td>256/256 (0)</td><td><b>735.9 s</b></td><td>1.21 / 7.67 s</td><td>1.28 / 7.37 s</td><td>4.13 / 51.14 GiB</td><td>0 / 0</td><td>0 / 0</td></tr>
          <tr class="hl"><td>E5a Pois: M2+M3 Full (32G matched)</td><td><b>256/256 (0)</b></td><td>755.3 s</td><td><b>1.05 / 4.46 s</b></td><td><b>0.97 / 3.22 s</b></td><td><b>0.96 / 2.83 GiB</b></td><td>3 / 0</td><td><b>6,031 / 103 (25.8 GiB)</b></td></tr>
          <tr class="sep warn"><td>E5b <i>N</i>=512: Stock <code>vLLM</code> (24G/24G + <code>fs</code>)</td><td>500/512 (<b>15</b>)</td><td>1,356.7 s<sup>&ddagger;</sup></td><td>93.4 / 345.5 s</td><td>93.2 / 353.2 s</td><td>634.7 / 119.6 GiB</td><td>0 / 0</td><td>0 / 0</td></tr>
          <tr class="warn"><td>E5b <i>N</i>=512: Static 50/50 (24G/4G+20G + <code>fs</code>)</td><td>403/512 (<b>109</b>)</td><td>1,243.8 s<sup>&ddagger;</sup></td><td>55.3 / 274.0 s</td><td>2.3 / <b>5.8 s</b></td><td>319.0 / 95.8 GiB</td><td>0 / 0</td><td>0 / 0</td></tr>
          <tr class="hl"><td>E5b <i>N</i>=512: M2+M3 Full (48G matched)</td><td><b>512/512 (0)</b></td><td>1,540.3 s</td><td><b>3.0 / 28.0 s</b></td><td><b>1.7 / 19.1 s</b></td><td><b>109.8</b> / 141.6 GiB</td><td><b>14 / 7</b></td><td><b>13,509 / 203 (50.8 GiB)</b></td></tr>
        </tbody>
      </table>
      <div class="tbl-note"><sup>&ddagger;</sup>Aborted early by client timeouts (2,288/2,352 turns for Stock; 1,863/2,352 for Static 50/50). Only <code>M2+M3 Full</code> completed all 2,352/2,352 turns (100%).</div>
    </div>
    <div class="fig-box">{fig6}</div>
    <div class="caption"><b>Figure 6:</b> Experiment E5 open-loop Poisson steady state (E5a) and <i>N</i>&nbsp;=&nbsp;512 scaling (E5b). (a) Under continuous 0.5&nbsp;agents/s arrivals, proactive reaping recycles 103 slabs (25.75&nbsp;GiB) to hold Tier-2 below 13.6&nbsp;GiB with 0 evictions, 0 spills, and &minus;94.5% NVMe writes. (b) At <i>N</i>&nbsp;=&nbsp;512, only <code>M2+M3 Full</code> finishes 512/512 cleanly while cutting NVMe reads &minus;82.7% and <code>HIGH</code> p50 by 53.5&times;.</div>
  </div>

  <h2>6. Trade-Offs, Limitations &amp; Related Work</h2>
  <p><b>Honest Trade-Offs:</b> (1) <i>Tier-1&harr;Tier-2 DRAM Copy Tax:</i> Staging blocks through <code>vLLM</code>&rsquo;s pinned Tier-1 before invoking <code>SecondaryTierManager</code> adds +6.5% (E1) to +11.3% (E4a 32B) makespan on single closed waves when NVMe is fast and uncontended; integrating slab allocation directly into <code>vLLM</code>&rsquo;s primary CPU connector would eliminate this extra copy. (2) <i>Fairness-vs-Spill Knob:</i> E2 (R4 vs. R5) quantifies how tightening <code>batch_max_wait_s</code> trades zero disk spills for 64.3% tighter <code>BATCH</code> tails and faster makespan. (3) <i>Single-Seed &amp; TP=1 Scope:</i> Each condition ran at deterministic <code>seed=42</code> (~9 hours total live Spark runtime); multi-seed error bars and AMD Strix Halo / Apple Silicon sweeps are planned next. Multi-GPU TP&gt;1 sharding is explicitly out of scope and rejected fail-fast.</p>
  <p><b>Related Work:</b> PagedAttention [2], SGLang RadixAttention [3], CachedAttention [4], Mooncake [5], and LMCache [6] optimize multi-tier prefix caching across dedicated inference clusters under fixed node RAM budgets. Firecracker [7] and REAP [8] pack serverless sandboxes independently of LLM inference. Our Paper&nbsp;1 (<code>CoPack-Agents v0.0.1</code> [1]) bridged zero-swap sandboxes and phase-aware eviction but left CPU KV static; <code>v0.0.2</code> removes that static wall via OS <code>mmap</code>/<code>munmap</code> slab swapping, two-phase conservation, tier-specialized eviction, proactive reaping with exclusive spill, and engine-agnostic QoS admission across 7B, 32B, and multimodal VLMs.</p>

  <h2>7. Conclusion</h2>
  <p>Static RAM splits break down under dense, phase-shifting local AI agent fleets. On live NVIDIA DGX Spark hardware, <code>CoPack-Agents v0.0.2</code> shows that coordinating OS <code>mmap</code>/<code>munmap</code> KV slabs, shrink-before-grow <code>cgroup v2</code> control, tier-specialized eviction, proactive reaping with exclusive spill, and smooth-WFQ admission eliminates 82.7%&ndash;99.3% of NVMe reads, speeds interactive <code>HIGH</code> QoS by 12&times;&ndash;53.5&times;, generalizes cleanly to 32B models and live multimodal VLMs with zero client edits, and scales cleanly to <i>N</i>&nbsp;=&nbsp;512 agents where both stock <code>vLLM</code> and static partitions fail. Code, tests, figures, and raw traces: <code>github.com/abhipatnala/copack-agents</code>.</p>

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
    <li>L. S. Brakmo and L. L. Peterson. TCP Vegas: End to End Congestion Avoidance on a Global Internet. <i>IEEE JSAC</i>, 13(8):1465&ndash;1480, 1995.</li>
    <li>B. Hui et al. Qwen2.5-Coder Technical Report. <i>arXiv:2409.12186</i>, 2024.</li>
    <li>Qwen Team. Qwen2.5 Technical Report. <i>arXiv:2412.15115</i>, 2024.</li>
    <li>S. Bai et al. Qwen2.5-VL Technical Report. <i>arXiv:2502.13923</i>, 2025.</li>
    <li>T. Heo and J. Weiner. Control Group v2 and Pressure Stall Information (PSI). <i>Linux Kernel Documentation</i>, 2024.</li>
    <li>G. Gerganov et al. llama.cpp: LLM Inference in C/C++. Open-Source Software, 2024.</li>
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
