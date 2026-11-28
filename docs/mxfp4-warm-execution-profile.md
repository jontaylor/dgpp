# MXFP4 warm prefill and verification profile

A two-rank GB10 profile on 17 November 2026 identifies execution costs on the
native MXFP4 deployment. Routed-expert kernels remain the largest target in
both phases. Warm prefill also spends substantial time in attention, dense
projections and communication. GPU idle gaps are a smaller part of these
captures, so removing host waits alone cannot explain a large speedup.
A running kernel does not establish full SM utilization or peak bandwidth.

## Capture and scope

The source was `68dbe581`, with implementation `80453335` in server SHA-256
`c870b9f50ed31a6f2e569e2333122e045c34e25225b319cb88bb4b890046513d` on both
ranks. The deployment used native MXFP4, fixed-depth-three DSpark (four target
rows per verification), 256 read buffers, eight workers, twelve execution
slots and the existing expert budget. Normal service configuration, port,
client alias and keys were preserved.

Nsight Systems captured CUDA API calls and individual graph nodes on both
ranks, with CPU sampling and context-switch tracing disabled. Existing MTP
phase and binding-publication timers were enabled only in the profiled
processes. No model build, transfer or other serving world ran during the
requests. Both ranks had zero process swap and matching final operation
streams. Normal production serving was restored before trace export.

A 2,209-token tool prompt was repeated three times before capture. A separate
24,317-token tool prompt was repeated twice before its capture. Prefix reuse
was disabled throughout. These are focused C1 diagnostics, not deployment
campaign rows or uninstrumented throughput claims.

| Profiled request | Prefill seconds | Engine decode tokens/s | Expert reads per rank, whole request |
| --- | ---: | ---: | ---: |
| Resident 2,209-token prompt | 1.387 | 54.06 | 0 GiB |
| Warmed 24,317-token prompt | 12.388 | 47.48 | 5.159 GiB |

The longer request remains a mixed execution/I/O case: approximately 98.97%
full-expert hits do not mean zero exposed miss cost. The preceding unprofiled
resident request took 1.382 seconds to prefill and decoded at 55.70 tokens/s;
tracing changed decode timing modestly.

## Largest costs

The prefill window runs from the first GPU operation to the first target
graph's demand gate. It includes initial draft setup and a short part of the
first verification; its span is about seven milliseconds longer than reported
prefill. Times below are rank-zero kernel durations; rank one showed similar
major execution costs. Concurrent kernel times are not additive.

| Prefill kernel family | Resident prompt, seconds | Warmed 24k prompt, seconds |
| --- | ---: | ---: |
| Routed FP4 grouped projections | 0.562 | 3.857 |
| Attention, including its partial-result merge | 0.205 | 2.244 |
| Dense GEMM/GEMV projections | 0.195 | 1.594 |
| Communication kernels, including rank waits | 0.127 | 1.362 |
| Hyperconnection operations | 0.081 | 0.822 |
| Shared experts | 0.066 | 0.569 |

The resident prefill also used 0.065 seconds of small-row b12x execution.
The longer prefill's routed gate/up projections took 2.406 seconds and down
projections 1.404 seconds in the main FP4 tile shape. Its attention window
kernel took 0.402 seconds, compressed-source attention 1.154 seconds and the
partial-result merge 0.660 seconds. These identify concrete kernel targets;
the trace does not establish that any of them has reached a bandwidth floor.

The resident request executed thirteen four-row target graph replays. Their
combined span was 0.754 seconds on rank zero and 0.748 seconds on rank one.
Rank-zero routed b12x execution took 0.414 seconds, dense projections 0.204,
attention 0.049 and communication 0.040. Shared-expert kernels took 0.197
seconds but had no shared-only interval within these target graph windows:
their work was hidden by other GPU work. Their duration is not an additional
0.197 seconds that another overlap optimization could remove.

Existing engine timers measured an average resident speculative cycle of
69.49 milliseconds: target verification 60.68, drafting 7.67, picking 0.94
and state handling 0.20. Verification includes the head and output handling
outside the captured backbone. The warmed 24k request averaged 73.49
milliseconds per cycle, including 64.87 verification and 7.62 drafting.

## Stalls and their limits

Across all GPU streams, resident prefill had 22–23 milliseconds with no
kernel, memcpy or memset active, about 1.6% of its window. The longer prefill
had 711–715 milliseconds, about 5.7%. These aggregate many short gaps; the
largest observed gap was under two milliseconds. Routing decisions,
metadata preparation and miss scheduling are relevant boundaries, but this
capture does not separate CPU computation, descheduling and storage waits
inside every gap.

Resident decode had 38–50 milliseconds of GPU-empty time over a roughly
0.899-second window. Only about eight milliseconds lay inside the thirteen
target graph windows. Repeated gaps around 0.8 milliseconds on rank zero
(and up to 1.3 milliseconds on rank one) occurred after hidden-state storage
and before the next host-driven collective. Source inspection connects this
boundary to materializing outputs, CPU token selection and starting the next
stage; it does not attribute every microsecond to one CPU function.

The resident target demand gates took about 4.7 milliseconds in total. In
the warmed longer request, gates took 61–62 milliseconds, of which 40–41
milliseconds had no other GPU work active. Engram readiness kernels took
88–100 milliseconds in that request's prefill window. Those waits matter,
but they are much smaller than its expert and attention execution costs.

Rank zero issued approximately 817,000 `cudaEventQuery` calls during the
resident capture and 891,000 during the longer capture, with about 0.31 and
0.35 seconds of summed API duration. The model polls graph completion while
checking demand flags. This overlaps GPU execution and is primarily a CPU
usage finding; those API durations are not extra wall time to subtract.
Likewise, summed `cudaStreamSynchronize` durations include GPU execution
already counted above and do not measure avoidable stall time.

## Work to advance or avoid

1. **Advance prefill shared-expert execution.** In
   `GlmMoeLayer::enqueue_host`, shared prefill work is issued in the routed
   grouped chain, after routing and host cache decisions. It depends on the
   FFN input, not expert IDs. A side stream can start that work before route
   readback and descriptor construction, using independent scratch and an
   event before ordered accumulation. The longer capture has about 0.569
   seconds of shared work and 0.711 seconds of GPU-empty gaps; these are
   opportunity sizes, not additive or promised savings. Resident verification
   already hides its shared work and should retain that behavior.
2. **Reduce prefill attention partial traffic.**
   `Csa2Layer::kPrefillSplit` is four, while prefill processes 128 rows per
   attention tile. Main and window attention write FP32 partial vectors;
   `csa2_attn_finish` rereads them, merges softmax statistics and applies the
   final transformation. A full 128-row, 32-local-head tile with four main
   splits and one window split reserves 40 MiB of partial vectors, excluding
   statistics. This is logical buffer volume, not measured DRAM traffic.
   First compare one/two/four main splits at the actual row/context shape;
   then consider a combined-source kernel that avoids these intermediates.
   The merge's 0.660 seconds is measured; changing splits also changes producer
   execution and reduction order, so both speed and numerical effects need
   checking.
3. **Keep selection and routine outputs on the GPU.**
   `SessionModel::finish_run` copies decode logits to pinned host memory and
   then copies them into `Outputs::logits`. It also materializes final hidden
   states, although the eager DSpark picker does not consume those host
   vectors. `local_row_maxes` and `mtp_row_max` scan host logits afterward.
   A serving output mode could return GPU maxima/candidates and retain full
   vectors only for logprobs, diagnostics or a required grammar fallback.
   Proposal prefixes are known before target execution, so per-row grammar
   state/mask preparation can move ahead of verification completion. Preserve
   exact constrained selection; simply dropping the mask is not an option.
   The measured pick phase is around one millisecond per cycle, so this is a
   bounded cleanup rather than the dominant throughput opportunity.
4. **Optimize the measured expert and dense kernels.** The resident target
   spends roughly 55% of its graph span in b12x and 27% in dense projections
   (overlap prevents adding these as an exclusive partition). Prefill also
   runs gate, up, activation and down as separate stages. A native MXFP4
   fused gate/up/activation candidate could reduce intermediate traffic, but
   its gain is unmeasured. Weight compression is another distinct option
   requiring quality evaluation. Earlier NVFP4 occupancy and W4A4 screens
   do not establish either success or failure for new MXFP4 implementations.
5. **Treat replicated rank work selectively.** Routers, indexers,
   compressors, hyperconnection operations and the low-rank query/window-KV
   projections are replicated across ranks; routed experts, shared experts
   and the larger attention/output projections are sharded. Router kernels
   alone used about 0.294 seconds per rank during the longer prefill, and
   index scoring/selection roughly 0.21 seconds. Computing those once would
   require transmitting their outputs and preserving ordering/graphs. Equal
   work on both ranks is not evidence of accidental duplicate expert
   execution, nor proof that another collective would be cheaper.

Existing reuse should be preserved: attention selections already carry
shape-checked reuse across layers, native expert layouts were not rebuilt in
the resident capture, shared verification work overlaps routed work, and
Engram already has chunk-ahead staging. The warmed larger request still shows
small residual Engram waits, but moving known gathers earlier is a secondary
opportunity here. Replacing graph polling with a wakeup mechanism could reduce
CPU consumption; a throughput claim needs its own comparison.

The next experiments should target prefill attention split/merge traffic and
earlier shared prefill execution, with resident b12x/dense execution as the
main verification kernel targets. No execution change or speedup from these
proposals is claimed by this profiling pass.

The first three follow-up changes and their focused serving screens are
described in [MXFP4 execution optimizations](mxfp4-execution-optimizations.md).

## Where a paged decode round waits on the two Sparks

On the 18 November MXFP4 deployment the engine keeps the DSpark draft experts
resident. It feeds the pending token and three proposals to the target in one
pass. A matching history continuation can supply two further proposals. All
608 target passes in the long-tool diagnostic below had four rows and six
routed assignments per row per layer.

| Stage | Data movement and dependency |
| --- | --- |
| Prepare the round | DSpark consumes accepted hidden state and token IDs. The engine assembles the proposed IDs and positions. The GPU gathers embeddings and computes Engram row IDs. A side-stream CPU callback gathers the rows from each rank's local Engram block cache or backing file into mapped staging. Only the two Engram consumers need their tables ready. |
| Attention | Each rank reads its resident projections and its attention cache, writes new positions and computes its attention output shard. The selected FP8 path packs the attention result for the output projection. The ranks reduce the partial output before the residual update and FFN input normalization. |
| Shared expert and routing | Both need the same normalized input. The graph forks the shared FP8 expert before top-six routing and writes its contribution into separate FP32 slots. A single GPU block tests the routed IDs against the layer's published native bindings. On a hit it groups just the live assignments and pads each group to eight. The b12x kernel consumes the layer's bindings directly. |
| Expert miss | The GPU publishes exact IDs in a mapped mailbox. The CPU primes local SSD reads, issues the resident subset and schedules ready misses using the service stream. The rank-local MXFP4 shard occupies 9 MiB on disk. Native binding changes are tracked by layer so the host rebuilds only affected tables. The gate must see completed expert outputs and valid bindings before the main stream can consume them. |
| Combine and communicate | Routed weights stay packed through the b12x input. The kernel takes BF16 activations and writes unweighted FP32 output slots. After the shared lane joins, the GPU accumulates the slots once in routing order, then the ranks reduce their FFN contributions. The next layer depends on this residual update. Both Sparks work on the same expert IDs using their own weight shards. |
| Verify and commit | The vocabulary-sharded head scores the rows. The engine obtains each rank's local candidates, applies any grammar constraint, exchanges winners and accepts the matching prefix. It restores the accepted position, retains the accepted hidden state and starts the next draft. These host decisions occur once per speculative round. |

Previously the graph and miss service both ran the shared expert on a serviced
layer. Each had access to the same input and weights. Giving the graph sole
ownership also allows its shared work to overlap routing and SSD service.
Using the published bindings directly removes a copy of 18 KiB at each layer,
or 720 KiB per rank per 40-layer pass. These are logical pointer-copy bytes.

A 24,292-token uncached tool call and six tool-enabled prose/code follow-ups
exercised 24,320 target layers per rank. On rank zero, 22,845 layers read zero
expert shards, 1,225 read one, and 250 read two or more. Mean GPU layer spans
include routing, computation, communication and any exposed service delay.

| Rank-zero mean layer time | Original | Shared expert once | Also fuse route packet | Also skip unchanged layer scans |
| --- | ---: | ---: | ---: | ---: |
| Zero expert reads | 1.404 ms | 1.384 ms | 1.370 ms | 1.369 ms |
| One expert read | 4.205 ms | 4.124 ms | 4.080 ms | 3.961 ms |
| Two or more reads | 6.853 ms | 6.797 ms | 6.801 ms | 6.723 ms |

The per-pass GPU timestamps locate 13.84 GiB of expert demand per rank in
the target verification of the first prose and code follow-ups. Including
their uncached prompt tails brings the two requests to 22.46 GiB per rank.
A zero-read layer can still require host service to prepare a resident
expert's native layout.

### Uninstrumented serving comparison

The last change submits binding transfers immediately behind miss kernels,
then waits once for both before releasing the graph. Each pass also reuses its
host hit-accounting buffer and clears only the request flag in each mailbox.
The production control was built at `1165a662` (SHA-256
`d697f037cbb5bab6be8da49d70a1f27197957a874b4289015dc414fca201e98f`).
The selected binary was built from the source committed as `cc20721e`
(SHA-256 `f606b6210dbf5d86646ee2cc5ce2dd6ff2a7017f1847f0b98d2f967a31c9dd6f`).

Each binary ran the same seven C1 requests on two independent process starts.
The ranges below are the two observed results. Every start matched the
generated tokens, tool arguments, finish reasons, accepted predictions,
round counts, expert read bytes on each rank and rank operation streams.
The code continuation reached its 320-token cap on every arm. Each serving
rank had zero process swap. This focused decode comparison used the existing
11,524-expert pool and fixed DSpark depth three with lookup tail two.

| C1 engine decode | Control tok/s | Selected tok/s | Control ms/round | Selected ms/round |
| --- | ---: | ---: | ---: | ---: |
| First prose and code follow-ups, with expert reads | 30.91–30.96 | 31.91–32.07 | 88.80–88.93 | 85.71–86.15 |
| Last three follow-ups, zero expert reads | 42.53–42.57 | 43.58–43.61 | 64.37–64.43 | 62.84–62.89 |
| All seven responses, including the tool call | 37.67–37.72 | 38.73–38.78 | 73.44–73.53 | 71.42–71.51 |

Throughput divides tokens produced during decode by total engine decode
time across the indicated requests. Cold prefill of the tool prompt took
36.97–36.98 s on the control and 37.03–37.07 s on the selected binary.

### GPU activity and weight traffic

A separate two-rank Nsight Systems capture sampled the `gb20b` hardware
metrics at 2 kHz. A Rust continuation ran three times with identical output.
Its first request read 5.06 GiB of expert records per rank and the two repeats
read zero. Sampling excluded the first and last 300 ms of each engine decode
window. On the selected binary the graphics/compute engine was active
98–99% of the time across those windows. On the first request the SM activity
counter fell below 10% in 11.8% of samples on Spark 1 and 12.7% on Spark 2.
On the read-free repeats the corresponding ranges were 0.65–0.68% and
0.93–1.03%. A waiting demand kernel can keep the engine active while most
SMs have no work. The control exhibited the same pattern. Sampling affected
latency, so the throughput comparison above uses independent unprofiled runs.

This counter set provides SM, issue, tensor and copy-engine activity. It
omits physical DRAM throughput. The warm 320-token code response gives a
separate estimate of the routed weights consumed. A matched one-token request
with the same cached prefix and 26 uncached prompt tokens isolated prefill
expert counts. Both requests were read-free. The remaining 78,860 distinct
(layer, expert) visits counted across 117 target passes represent 6.15 GB of
packed expert weights per pass per rank, or **98.1 GB/s per Spark** over the
7.334 seconds of engine decode. This counts the 9,123,840-byte packed codes
and scales once per selected expert per layer invocation. Cache reuse,
physical rereads, attention, dense projections, the draft and other traffic
all affect the memory controller's actual byte count.

### Prefetching resident weights during decode collectives

Each rank can start reading the next known weights into its own L2 while
the current layer waits for its tensor-parallel reduction. The attention
reduction provides a window for the FFN norm, router and shared expert. The
FFN reduction provides a window for the next layer's attention or Engram
projection. Window size is a byte cap per boundary per rank. Routed experts
continue to use the existing demand path and local SSD cache policy.

The paged target graph captures the side stream's first window and joins
the stream once at the end of the layer loop. Replay therefore issues the
boundary reads without a per-layer CPU launch or host barrier. The serving
setting also enables boundary prefetch in the draft. The diagnostic used the
light issue rate with attention-internal prefetch off.

The C1 comparison used the same two-Spark binary on every start, built at
`fafa9116` (SHA-256
`e9b2eaff13e4e0e7e5ab0eb830ee0ba784ce6d797cc62694e69f45b268bc904c`).
Each start began with the 24,292-token tool prompt at zero cached tokens,
then the same six prose and code continuations. The two first continuations
exercise SSD demand. The final three read zero expert bytes on both ranks.
Engine decode throughput divides the total tokens generated after prefill
by the total decode time for the indicated group.

| Boundary window per rank | Warm decode, zero expert reads (tok/s) | Decode with expert reads (tok/s) | All seven responses, decode only (tok/s) |
| --- | ---: | ---: | ---: |
| Off, two starts | 43.49–43.60 | 31.79–32.10 | 38.68–38.79 |
| 4 MiB | 43.86 | 32.23 | 39.04 |
| 8 MiB | 44.42 | 32.45 | 39.47 |
| 12 MiB | 44.41 | 32.44 | 39.41 |
| 16 MiB | 44.63 | 31.90 | 39.23 |
| 20 MiB | 44.88 | 32.61 | 39.75 |
| 24 MiB | 44.82 | 32.38 | 39.63 |

20 MiB led the width comparison on both decode groups. The 0.06 tok/s warm
difference between 20 and 24 MiB is smaller than the spread of the two off
starts. Cold tool prefill took 36.89–36.90 s with prefetch off, 36.96 s
at 20 MiB, and 36.79–40.23 s across the other widths. These boundary reads
run only during decode.

The canonical deployment repeated the 20 MiB workload at 44.83 tok/s warm
and 32.78 tok/s with reads. Its cold prefill took 36.93 s. Separate timed
starts isolated the change within the speculative round. Across the same 316
read-free rounds, mean target verification fell from 55.91 to 54.14 ms and
drafting took 6.67 ms in both configurations. The two ranks generated matching
operation streams, accepted the same proposals, and agreed with the control
on outputs and expert bytes. Both ranks had zero process swap. These timings
measure latency and throughput; physical DRAM bandwidth was unavailable.

### Grouping adjacent expert records on local SSD

Each rank reads its own MXFP4 shard from local NVMe. When consecutive
expert records have reserved staging buffers, the reader can fill several
buffers with one `preadv` call. Direct I/O on these GB10 hosts required
64 KiB alignment for the component buffers. Each NVMe block queue also
reported a 256 KiB hardware request limit. The file-call count measures
submissions by DGPP. The kernel and device can split those submissions.

At revision `d7d7f258`, both ranks used binary SHA-256
`e13f6814ba1b37623717d266ed6aac9795d9fbd50944bf56dd03bbf387bc28a3`.
Every width used 20 MiB boundary prefetch and resident DSpark graph replay.
On the cold 24,292-token tool call each rank read 101.40 GiB. One record
per submission took 207,666 file calls per rank. Four took 55,093–55,719.
The generated responses, accepted drafts, rank operation streams and
per-rank expert bytes matched at every width. Both ranks had zero process
swap. These are single-client diagnostics.

| Maximum records per submission | Fresh process starts | Cold prefill (s) | Decode with expert reads (tok/s) | Warm zero-read decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 36.90–36.97 | 32.65–32.82 | 45.04–45.06 |
| 2 | 1 | 36.50 | 32.75 | 45.11 |
| 4 | 2 | 37.45–37.60 | 32.89–33.03 | 45.12–45.15 |
| 8 | 1 | 37.37 | 32.90 | 45.06 |
| 16 | 1 | 38.51 | 32.58 | 45.15 |

Four records improved decode with expert reads on both starts while
extending cold prefill. The phase-specific controls select the maximum
prefill group with `DGPP_EXPERT_PREFILL_ADJACENT_READS` and decode group
with `DGPP_EXPERT_ADJACENT_READS`. Omitting the prefill override uses the
decode setting for both phases.

### Where warm verification spends time between GPU launches

A two-rank Nsight Systems capture followed the same 96-token code completion
through 31 speculative rounds. Both ranks served every routed expert from the
resident cache. The capture used the paged target graph, resident draft replay,
20 MiB boundary prefetch and four-row verification. The target accepted 65
proposals in each capture.

From the first route packet in layer 0 to the end of the routed kernel in
layer 39, the baseline averaged 53.46 ms per pass on each rank. Taking the
union of the GPU kernel intervals leaves 0.225 ms on rank 0 and 0.220 ms on
rank 1 with no kernel running. Between the end of that span and the next
pass's first packet, the 30 complete intervals averaged 10.52 ms. The
corresponding kernel-free times were 1.14 and 1.39 ms. That interval includes
the target vocabulary projection, distributed token selection, drafting and
the beginning of the next target pass. A kernel can be waiting for memory or
its peer while it appears active. These intervals measure GPU scheduling
and overlap, with profiler overhead included.

The packed b12x reader also ran with lower L2 retention on its weight codes.
Across the 40 routed kernels per pass, rank 0 went from 28.93 to 28.52 ms
and rank 1 from 28.59 to 28.97 ms. The first-packet-to-last-routed interval
was 53.82 ms with the hint. The two ranks execute concurrently, so adding
their kernel times would misstate the latency seen by a request.

The baseline serving binary was built from `2df097cf`, SHA-256
`ed15cfc94f1a7b2ff8ec444ba075ddbdebac20bbabe2036104bb8d0b59583bbe`.
The comparison linked the low-retention b12x export from `37de8533`, SHA-256
`fb50bffe2dc673c30f13670265749050a78d29303db3bb0c31a63047731a0e3c`.
These are single-request diagnostic traces. Uninstrumented serving runs
determine the deployment choice.

### Compact staging for the four-row dense projections

The grid-scaled FP8 projections load only the live BF16 activation rows
from global memory. The standard kernel reserves two shared-memory panes
of 16 rows each and initializes the unused entries once per block. With
`DGPP_MMA_COMPACT_ACTIVATIONS=1`, launches with one through eight rows
reserve only the live rows in each pane. The tensor-core instruction still
computes a 16-row tile. Its discarded outputs reuse valid activation
fragments. Weight traffic, split-K boundaries and the stored rows' MMA
accumulation order stay the same.

In the four-row verification case this frees 12,672 bytes of shared memory
per block. The two-Spark control/candidate/candidate/control comparison
passed the row-invariance and projection tests and preserved serving output
and acceptance. Compact staging had mixed projection timings and did not
improve warm serving throughput across the four starts. The deployment
continues to use the standard staging.

### Packed expert reads inside a warm verification pass

The TP2 replay used four target rows with six routes per row. Across 34
recorded layer calls, the mean was 17.59 distinct expert shards per rank.
Each shard contains 9,123,840 packed weight and scale bytes. The replay
rotated eight copies of the prepared weights and checked routed FP32 outputs
against the original reader. Synthetic activations and real routing IDs
were identical across variants.

With five copy stages and low L2 retention for the weight codes, mean
expert time was 679.18 µs. That represents **236 GB/s of distinct expert
payload per Spark**. The numerator counts each selected shard once. It
excludes activations, scratch traffic and physical rereads. The advertised
273 GB/s would take about 588 µs to read the same payload from DRAM once.
The difference is a comparison of byte volumes and elapsed time. The
hardware trace does not measure how many of those bytes hit L2.

Moving the routed activation address lookup outside the K loop and issuing
the packed weight and scale copies first reduced mean replay time to
678.77 µs. It won 19 of the 34 route groups. In two fresh C1 starts per
configuration, the three read-free serving continuations ran at 45.53–45.58
tok/s for the original schedule and 45.48–45.52 for the changed schedule.
The first two continuations, which needed expert reads, ran at 33.12–33.18
and 33.22–33.28 tok/s respectively. All seven responses and accepted
proposals matched. These are engine decode rates in a targeted comparison.

The source for the export options is `92d3684a`. The compared server hashes
were `2b15ef35ff7a9f7743bd75529584f3f6d984a19e1a79a9a1e4f3470b53f0f074`
and `ba0f1f1de65d7315797fa8bdf259df03d9a9a6537996648c7164a28c46d111bf`.
To reproduce the candidate export, add `--reuse-route-offset` and
`--stage-weights-first` to `--format mxfp4-nibble --pipeline-stages 5
--stream-weight-codes`. The down projection's copy depth can be set
independently with `--down-pipeline-stages`.

### Which work already overlaps during decode

The two-rank, 31-round resident trace described above also identifies which
kernels ran simultaneously. The following values are elapsed milliseconds
per target pass between the layer 0 route packet and the last routed kernel
in layer 39. Each row measures the union of its intervals on one GPU.

| Interval | Spark 1 | Spark 2 |
| --- | ---: | ---: |
| Whole span | 53.46 | 53.46 |
| Routed expert active | 28.93 | 28.59 |
| Routed expert running alone | 24.48 | 24.01 |
| Dense projection running alone | 6.65 | 6.67 |
| TP collective active | 2.19 | 2.66 |
| TP collective running alongside L2 prefetch | 2.09 | 2.56 |
| Shared expert running alone | 0.014 | 0.010 |
| No kernel running | 0.225 | 0.220 |

The TP collective already overlaps weight prefetch for about 95–96% of its
duration. Eliminating every kernel-free interval in this span could recover
at most 0.23 ms per pass. The larger opportunities are inside active kernels
and in the number of target passes needed to generate the answer. Between
successive spans, the ranks spent 5.22–5.33 ms running projection kernels
alone. Only about 0.05 ms of that 10.52 ms interval had a CUDA copy active
with no kernel running. Device loads in kernels, including weight reads on
the unified memory bus, are invisible to the CUDA copy count.

Inside the target span, the two attention output projections were the
largest sites running alone after the routed experts. The split-K
`wo_b` launch (80 × 2 blocks of 256 threads) accounted for 4.03–4.11 ms
per pass. The preceding `wo_a` projection accounted for 2.95–2.97 ms.
The corresponding intervals exclude every other kernel and CUDA copy on
that rank. This identifies about 7 ms of exposed attention output work
in the captured four-row shape.

The vocabulary head accounted for most of the projection time between those
spans. Each of the 30 complete intervals contained two full reads of the
rank-local head, one to verify the target and one to propose the next block.

| Mean per interval (ms) | Spark 1 | Spark 2 |
| --- | ---: | ---: |
| Target vocabulary projection | 2.05 | 1.98 |
| Draft vocabulary projection | 2.05 | 2.00 |
| Time across both projections with no overlapping kernel or CUDA copy | 3.99 | 3.87 |

Each projection reads a 64,640 × 5,120 shard. Its lossless 12-bit weight
payload is 496 MB per rank, excluding row metadata and escapes. The two
observed projection rates correspond to roughly 242–251 GB/s of packed
payload per Spark. For comparison, one pass through those bytes at the
advertised 273 GB/s takes 1.82 ms. The draft and target consume different
hidden states. A history match that supplies a complete proposal can skip
the neural draft projection while preserving target verification.

### Reusing the aligned prefix in a tool reply

When DSpark commits several tokens in one verification pass, the committed
prefix can cross a cache block boundary inside that pass. The eager engine
can save the target and draft state at that interior row. A fixture resumes
with a changed suffix and compares prefill, draft and verification logits
bit for bit with a snapshot taken at the same position during ordinary execution.

The two-Spark comparison used the same directory request, actual directory
entries and follow-up at concurrency one. On two fresh starts each, the
previous binary (`ec9a7886`, SHA-256
`c1e700be2cd9eaa898ceb835167044c9b8b4cf0802df449223a4f890e9e19b88`)
attached 24,192 reply-prefix tokens and processed 178. With the interior
snapshot (`37ca0482`, SHA-256
`92ebbaa02c9960797c67e7db8b8ffeea72c1f8c42006194d3f7cb5e4f2f51f84`),
those figures were 24,320 and 50. Across the two warm directory exchanges
on each start, combined call and reply wall time fell from 1.95–1.99 s to
1.60–1.73 s. The first exchange after the workload change took 2.39–2.42 s
before and 2.49–2.51 s after. The request still needed nine verification
rounds to produce the tool call. These are direct service times for the
tool-enabled conversation, including prefill on both legs.

### Four-token history tail on a completed edit

The tool-enabled edit contains 82,756 prompt tokens and requires reproducing
a small Python fixture with exactly one value changed. Each arm ran the edit
three times. The last two reused 82,688 prompt tokens, read zero expert bytes
and returned the correct 376-token answer. A separate directory request
checked the tool name, its arguments and the reply after the tool returned.

The two configurations below used the same `37ca0482` binary and fixed neural
depth three. The wider configuration also lets a sufficiently long history
match supply the complete proposal block. The target verifies the proposed
tokens in both cases.

| C1 measurement | Two extra tokens | Four extra tokens with whole-block lookup |
| --- | ---: | ---: |
| Warm edit, engine decode (tok/s) | 74.38 | 87.87 |
| Warm edit, complete request (s) | 5.41 | 4.65 |
| Target passes per completed edit | 65 | 50 |
| Target passes per directory tool call | 9 | 7 |
| Warm directory call plus reply (s) | 1.69 | 1.56 |
| Ordinary warm prose and code, zero expert reads (tok/s) | 46.38 | 46.45 |
| First prose and code continuations, with expert reads (tok/s) | 33.63 | 33.53 |
| Cold 24,292-token tool prefill (s) | 36.53 | 36.85 |

These are one process start per configuration with both ranks at zero swap.
The directory time averages two completed exchanges. The seven standard
responses matched, including both prose and code continuations. The wider
tail helped where the prompt contained text the answer needed to reproduce.

A fresh start on revision `f0a3a1f7`, SHA-256
`aecb709392c95b404d4f33bdf43578e3154f664f55b1c22cea74907fd9156297`,
repeated the wider result at 87.85 tok/s for the edit and 1.56 s for the
directory exchange. The two-token and four-token warm edits each processed
68 uncached prompt tokens. Rank-local expert executions over the whole
request fell from 71,863 to 67,774. Wider verification reuses some experts
across rows and still needs more distinct experts in an individual pass.

This revision can also shorten the optional history tail when requests join
a batch. On a 16-row fixture, a single request committed eight tokens,
three requests each committed five on the next tick, and the original
request went back to eight when it ran alone. On both Sparks, 16 simultaneous
tool calls returned the requested name and exact path, each in 180 output
tokens. The scheduler recorded 16 requests in one decode step and the ranks'
operation streams matched. This checks service capacity on a constrained
request. Concurrency throughput requires the deployment campaign.

The native packed-scale expert object on these builds uses five copy
stages, low-retention weight-code loads and the native FP4 nibble decoder.
After generating the standard NVFP4 and MXFP4 b12x objects, generate the
packed-scale specialization in the same AOT directory on SM121:

```sh
python scripts/export_b12x_moe.py --format mxfp4-nibble --pipeline-stages 5 \
  --stream-weight-codes --nibble-decoder native-fp4 --output "$aot_dir"
```

Configure the server build with `-DDGPP_B12X_AOT_DIR="$aot_dir"`. The
two-rank MXFP4 streaming template contains the runtime settings. The
expert policy after the November 20 deployment is whole-expert caching
on local SSD with 110,763,579,392
bytes per rank budgeted for paging, including its staging and execution
space and the resident draft experts. The target graph issues 20 MiB
merged-range prefetch windows alongside TP collectives.

### Moving work across the draft and target boundary

The two-Spark screen used fixed depth three, the four-token lookup tail and
the same native expert object throughout. Each experimental setting used a
fresh process. Prose, code, tool arguments, acceptance counts and per-rank
read volumes matched the wider-tail reference for all seven requests. The
LRU implementation passed executable checks in each arm. Times below use
engine decode for prose and code and combined service wall time for the
two warm directory exchanges.

| Change from wider-tail reference | Warm decode (tok/s) | Decode with reads (tok/s) | Directory exchange (s) |
| --- | ---: | ---: | ---: |
| Reference before individual changes | 46.55 | 33.51 | 1.560 |
| Project draft input after the last required target layer | 46.27 | 33.51 | 1.567 |
| Project draft input during token selection | 46.49 | 32.86 | 1.577 |
| Route before issuing shared-expert reads | 46.23 | 33.56 | 1.587 |
| Return tile winners for neural draft logits | 46.52 | 33.56 | 1.580 |
| Draft tile winners plus sparse grammar fallback | 46.48 | 33.39 | 1.589 |
| Reference after individual changes | 46.51 | 33.65 | 1.582 |

Both ranks captured and used the side-stream projected input. Earlier issue
can compete with work still running on the same memory controller. The
timings show the net effect of each schedule. They cannot isolate a change
in physical bus utilization.

Two separate fixed-width checks kept the lookup tail at two and changed
the neural depth. Depth two took 109 prose and 144 code verification passes.
Depth four took 74 and 113. Depth three took 82 and 117. Six of the seven
standard responses changed at depths two and four, so their respective
42.29 and 43.76 warm tok/s also reflect different generated text. The
completed LRU and directory tasks passed at both widths.

The final comparison also tested limiting the neural vocabulary head to
the required proposal rows, omitting unused confidence, and returning
only the picked chain token (`DGPP_DSV41_DRAFT_OUTPUTS=compact`). On two
starts, warm decode was 46.43–46.54 tok/s and decode with reads was
33.43–33.55 tok/s. With the ordinary draft outputs these ranges were
46.51–46.55 and 33.51–33.65. The completed warm edit took 4.65 versus
4.64 s, respectively. The selected template uses ordinary draft outputs.

Against the preceding production binary (`fafa9116`, SHA-256
`e9b2eaff13e4e0e7e5ab0eb830ee0ba784ce6d797cc62694e69f45b268bc904c`),
the selected two-Spark configuration produced the following focused
single-client results. Each range spans two fresh starts. The older
configuration also completed the checked LRU task.

| Measurement | Preceding deployment | Selected deployment |
| --- | ---: | ---: |
| Warm prose and code, zero expert reads (engine tok/s) | 44.81–44.83 | 46.51–46.55 |
| Prose and code with expert reads (engine tok/s) | 32.55–32.71 | 33.51–33.65 |
| Cold 24,292-token tool prefill (s) | 37.39 | 36.51–36.61 |
| Completed warm LRU implementation (engine tok/s) | 57.49–57.58 | 59.91–60.27 |

The separate service and kernel measurements support this recipe for
single-client tool traffic. Physical DRAM bandwidth, throughput under a
sustained concurrent workload and performance on long generations from
new user conversations remain open.

### Completed turns through the coding client

On the selected binary, Codex used the configured `spark-primary` route
through OpenCodex. A request to run `pwd` executed the shell command once
and returned the correct directory on both attempts. Client wall time fell
from 20.97 to 3.97 s as cached input rose from 17,408 to 35,072 tokens
across the model calls in the turn. Both attempts used 16 decode steps.

A separate turn fixed an out-of-order update in a Python function, edited
the file and ran the existing tests. Both implementations preserved the
tests and passed an independent check with one-pass inputs, timestamp ties
and falsy values. The initial run took 38.96 s. Repeating from the original
source in the same directory took 22.11 s. The repeat computed 1,061 prompt
tokens and spent 4.13 s in prefill and 15.08 s in 201 decode steps. The
client reported 802 and 742 output tokens across the two turns. Differences
in cache reuse and generated work both affect these wall times.

A third task required creating an interval-coverage implementation from
scratch. The agent ran the visible tests, and its code passed 200 independent
randomized cases plus a case spanning a quadrillion positions. The turn
took 64.85 s, including 18.26 s in prefill and 43.65 s in decode. The
service accepted 1,363 draft tokens in 549 passes, or 2.48 per pass.
On a second attempt with the source removed, the agent again wrote a
passing implementation and ran its own 3,000-case check. The client reached
its 85 s time limit before it received a final answer. That attempt gives
no completed-turn latency. Warm cache reuse alone cannot predict how many
tool calls or output tokens the agent will choose.

### Resident verification on the deployed MXFP8 draft head

On 19 November both Sparks ran the selected MXFP4 binary from `f0a3a1f7`,
SHA-256 `aecb709392c95b404d4f33bdf43578e3154f664f55b1c22cea74907fd9156297`.
The profiled Rust continuation reproduced the earlier 96 output tokens, 31
target passes and 65 accepted predictions. It processed 26 uncached prompt
tokens, read zero expert bytes on both ranks and produced identical rank
operation streams. The ordinary service was restored after capture.

| Mean GPU time per target span (ms) | Spark 1 | Spark 2 |
| --- | ---: | ---: |
| First route packet to last routed kernel | 53.07 | 53.02 |
| Routed experts running alone | 24.49 | 23.57 |
| Attention output `wo_a` running alone | 3.02 | 2.94 |
| Attention output `wo_b` running alone | 4.11 | 4.01 |
| Query expansion `wq_b` running alone | 1.23 | 1.57 |
| CSA index scores running alone | 1.05 | 1.05 |
| Neither a kernel nor a CUDA copy running | 0.24 | 0.25 |

The table covers 31 spans. The two output projections had no overlapping
kernel or CUDA copy in these spans. The `wo_b` time counts the main
projection with two K splits. The subsequent reduction has its own kernel.

| Mean GPU time in the 30 complete intervals between spans (ms) | Spark 1 | Spark 2 |
| --- | ---: | ---: |
| Whole interval | 9.91 | 9.96 |
| Target vocabulary projection, lossless 12-bit weights | 2.14 | 1.97 |
| Draft vocabulary projection, MXFP8 | 1.47 | 1.39 |
| Draft Markov bias across three positions | 0.301 | 0.295 |
| BF16 rescoring across three positions | 0.015 | 0.016 |
| Draft projection start through final pick collective end | 2.16 | 2.16 |

The last row includes the draft projection, bias, rescoring, confidence,
pick collectives and gaps between them. Each MXFP8 head reads a logical
341,299,200-byte weight and scale payload per rank. Dividing by projection
time gives 232–245 GB/s of logical payload. Physical memory-controller
throughput was unavailable. The measured rescoring leaves at most 0.016 ms
per neural round to recover. A 10% reduction in `wo_b` projection time at
this shape would save about 0.4 ms per pass before downstream effects.

### Where a 16-minute branch review spent its time

The real Codex review went through OpenCodex to this two-Spark deployment.
It completed in 963.823 s across 34 sequential model calls. All 34 matched
rank-zero retirement records by timestamp and exact input, cached-input
and output counts. The service spent 118.788 s in request prefill and
834.9 s in request decode, or 86.6% of the client wall time in decode.
About 10.1 s fell outside those request clocks, including client and tool
work. The scheduler rounds each logged request's decode time to 0.1 s.

Across the calls, 2,372,480 of 2,460,316 input tokens came from prefix
cache. The service computed 87,836 input tokens and generated 34,290
output tokens. The client counted 26,175 of those as reasoning tokens.
Excluding each call's first token, decode delivered 34,256 tokens in
10,623 passes, or 3.225 tokens/pass and 41.03 tokens/s of request decode.
The input total counts reused conversation prefixes on each call. The
longest individual prompt was 113,732 tokens.

For the next review, use its completed Codex rollout and the UTC
rank-zero serving log covering that turn:

```sh
python scripts/serve_agent_turn.py "$rollout" "$rank_zero_log"
```

The command defaults to the last completed turn in the rollout. Pass
`--turn-id` to select an earlier turn or `-` for a log piped from the
serving host. It reports per-request wall clocks. Under concurrency these
clocks can overlap. Missing or ambiguous matches produce an error.

### Exact TP2 attention output projection

Each target layer projects four verification rows through a rank-local
5,120 × 4,096 `wo_b` matrix. The ordinary path writes two FP32 partial
sums to global scratch and launches a reduction. The exact kernel gives
the two K halves to two warps of the same block. They reduce through
shared memory and write BF16 output directly. Weights, scales, activation
precision and accumulation order match the ordinary path. The fast path
supports one through eight rows and needs no additional persistent memory.

The first version used 512-byte copies and explicit L2 lookahead. At
four rows its median fell from 96.94 to 79.71 µs in a graph replay
rotating five synthetic matrices. During warm serving, each rank executed
the new kernel 1,240 times across 31 verification passes, with zero expert
reads. The mean time from projection start through reduction completion
was 107.41 → 109.28 µs on Spark 1 and 104.98 → 107.50 µs on Spark 2.
The separate, uninstrumented C1 comparisons also showed no decode gain.

Changing the synthetic weight base offset by up to 12,032 bytes preserved
the five-matrix advantage. Increasing the rotation to 40 distinct matrices
(800 MiB of weights per rank, one matrix per target layer) removed it.
On that rotation the 512-byte version took 95.84 µs versus 94.74 µs for
the ordinary path. The replay demonstrates sensitivity to weight reuse.
It does not measure cache hit rates or physical DRAM traffic.

The revised kernel issues both 1,024-byte copies for each row of its K
half before consuming the first window. It uses the low-retention bulk
load and omits the separate L2 prefetch. The integrated four-row replay
took 97.38 µs versus 101.84 µs for the ordinary path. Output bits matched
for every width from one through eight, including comparison with
separate single-row launches. Reproduce the 40-matrix geometry with
`dsv41_verify_dense_bench --wo-b-mxfp8 4 40`.

A targeted two-Spark C1 comparison ran the ordinary, exact, exact and
ordinary modes on the same binary built at `c30b4490` (SHA-256
`b7adc6e0a4b1687f54089b55d2a3d8cf528e802f1bce65450388c09894e93e89`).
Across the two runs of each mode, pooled engine decode was 46.66 versus
46.51 tok/s on zero-read warm continuations and 33.71 versus 33.59 tok/s
on continuations requiring expert reads. Mean cold 24,292-token tool
prefill was 36.55 versus 36.62 seconds. The tool call and reply, prose and
code outputs, speculative acceptance and expert bytes matched. Both ranks
had zero process swap and matching nonempty operation streams in each run.
The ordinary projection remains the deployment choice.

A separate Nsight capture of the two modes used a 32-token coding response
and reduced the expert budget by 3 GiB per rank to leave room for profiling.
Both modes attached 24,448 prefix tokens, read zero expert bytes and
accepted 21 draft tokens in ten passes. Across 400 projections per rank,
mean `wo_b` time including the reduction went from 106.26 to 108.32 µs on
Spark 1 and from 106.84 to 108.33 µs on Spark 2. This locates the loss
inside the projection even after removing its second kernel launch.

#### Following the result through the TP2 fold

The fusion hypothesis was that removing the global partials and reduction
would let both ranks reach the attention fold sooner. At four rows it
eliminates 160 KiB of partial writes and the corresponding reads per layer.
The ordinary kernel already completed its reduction, including the gap
before launch, in about 2.0 µs. Recovering all of that time with an equally
fast main projection would save about 0.08 ms over 40 layers, before peer
waits, in a roughly 62 ms profiled round.

In the same 400 layer visits per rank and mode, the time from the end of
`wo_a` to the first `wo_b` kernel was 0.47–0.49 µs. From the projection's
last write kernel ending to the TP fold starting it was 0.56–0.59 µs.
Every projection ran as a graph node with zero recorded overlap with
another kernel, CUDA copy or memset on its rank. The FFN weight prefetch
still overlapped the fold in both modes. From `wo_a` completion to the
first downstream residual update, the mean went from 156.88 to 153.53 µs
on Spark 1 and from 138.55 to 141.98 µs on Spark 2. Those are local
elapsed intervals with an intervening collective. Adding them would
double-count shared progress. The extra projection time was on the GPU,
with graph replay active and zero expert reads.

#### Replaying the producer

`dsv41_verify_dense_bench --wo-b-handoff` varies one part of the serving
sequence on a single GB10. Four rows pass through the same 40 synthetic
`wo_b` matrices in the same order, with identical BF16 inputs and outputs
checked across every layer. The real MXFP8 `wo_a` kernel either supplies
the input immediately beforehand, writes the same values to an independent
buffer while `wo_b` consumes precomputed values, or is omitted from the
timed graph. A per-layer activation buffer keeps the consumer's addresses
identical across cases. Serving reuses layer scratch. The dependent and
independent cases stream identical producer weights. CUDA event timing
covers each complete sequence.

| Producer before `wo_b` | Fused minus ordinary time per layer on Spark 2 |
|---|---:|
| Omitted, inputs precomputed | −3.65 to +1.50 µs |
| Writes the input consumed by `wo_b` | +6.78 to +10.06 µs |
| Writes an independent buffer | +16.18 to +19.69 µs |

Each range spans the medians of paired differences from four process
starts, with 12 rotating rounds per start. A positive value favors the
ordinary path. Adding the producer reproduced the reversal on one GPU.
Writing directly to the consumer's buffer reduced the fused penalty in
all four runs. In an initial two-start screen without the independent
buffer case, the isolated fused path was 0.21–3.79 µs slower and the
dependent pair was 10.12–12.99 µs slower. The isolated ranking varied.
The penalty with the producer present reproduced across both screens.

One behavior fusion lost is activation sharing. In the captured grid,
eight warps share a staged activation window across 64 output columns in
the ordinary block. The fused block covers eight output columns and its
two warps read separate halves of the BF16 input directly. More blocks
consume the same activation addresses. The trace reports 49,664 and
35,104 shared-memory bytes per block respectively. Both fit at most two
blocks per GB10 SM by that limit, giving ceilings of 16 and four resident
warps. The trace supplies allocation sizes. Actual warp occupancy and
physical DRAM traffic remain unmeasured.

A targeted attempt to hide the direct input load prefetched each
128-byte activation line into L1 before waiting for the corresponding
weight window. With `wo_a` producing the input, it increased the median
paired sequence time by 3.88–4.51 µs per layer against the same fused
kernel without the hint across three process starts. The projection
outputs matched.

**Outcome.** The ordinary kernel serves the measured workload. The
classification of fusion as a design is inconclusive. The experiment
identifies a reproducible integration penalty and rejects the simple L1
hint. The relative contributions of cross-warp reuse, weight streaming
and memory-latency hiding remain open.

### Decode priorities for a long tool-using review

The November 19 review used 834.9 seconds of request decode across 10,623
target passes. Every millisecond removed from every pass would have saved
10.6 seconds. The four longest decode calls accounted for 408.9 seconds
(49%). Grouping all 34 calls by their prompt length gives the following
pass-weighted results. Each band's decode seconds, tokens and passes sum
back to the recorded turn.

| Prompt tokens at call entry | Calls | Passes | Request decode (s) | ms/pass | Decode tokens/pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Below 32,768 | 4 | 291 | 26.4 | 90.7 | 4.04 |
| 32,768–65,535 | 8 | 2,420 | 186.7 | 77.1 | 3.21 |
| 65,536–98,303 | 16 | 4,186 | 331.6 | 79.2 | 3.32 |
| 98,304 and above | 6 | 3,726 | 290.2 | 77.9 | 3.06 |

Pass cost has no monotonic trend across these calls. The final call alone
took 154.5 seconds, with 2.97 tokens/pass over 2,042 passes. The review log
lacks per-pass expert reads, proposal sources and verification widths.
Context, acceptance, SSD service and width can all change together.

#### What holds up the next layer on resident hits

The separate, zero-expert-read Rust capture on the selected binary
(`f0a3a1f7` above) used four verification rows at a roughly 24K context.
For each of 31 passes and 40 layers, follow the GPU route packet through
b12x, the shared expert's down projection, the ordered slot sum, the FFN
TP fold and the first dependent residual update. The routed expert lane
finished last on **all 1,240 visits on each rank**.

| Mean elapsed time per layer (µs, local GPU clock) | Spark 1 | Spark 2 |
| --- | ---: | ---: |
| Routed kernel | 715.9 | 689.6 |
| Shared down completion to routed completion | 612.1 | 589.2 |
| Routed completion to slot sum start | 0.82 | 0.78 |
| FFN TP fold | 26.9 | 55.4 |
| Routed start to dependent residual start | 746.7 | 748.9 |

The faster routed lane often paid the difference in the fold. Across
matched layer visits the difference in routed durations and the difference
in time from routed completion to residual start had correlation −0.946.
The smaller 400-visit ordinary-projection capture described above reversed
which Spark averaged the longer routed duration and showed the same
relationship (−0.934). This compares durations at the same logical layer.
No subtraction of timestamps between machines is required.

Inside the 53 ms target span, intervals with neither kernels nor CUDA
copies active totaled 0.24–0.25 ms per pass. In the 30 complete intervals
from the last routed completion to the next first-layer packet, an interval
union including kernels, copies and memsets found 0.90/1.60 ms idle on
Spark 1/2 out of 9.91/9.96 ms. Only 0.023 ms per rank had a copy or memset
as its sole activity. The rest includes the target head, rollback and picks,
proposal work and the next first layer. A gap on one GPU can coincide with
useful work on its peer. Device loads issued inside kernels are outside
the CUDA copy count.

#### Where expert misses add time

On the two ordinary-projection starts of the `c30b4490` comparison above,
the first prose continuation took **86.6–86.8 ms/engine pass** versus
**59.0–59.1** on its zero-read repeat. Code took **77.6–78.3** versus
**58.5–58.6**. Each comparison held the generated output and pass count
fixed (82 prose, 117 code). Decode-step timers exclude the uncached
prompt tail. The file-byte counters include it.

An earlier four-row MXFP4 capture with per-layer timestamps allows a
closer comparison. Pair the first prose and code with their respective
last warm repeats by request, pass ordinal, layer and rank. The repeats
had zero expert reads. The table gives Spark 1's mean **difference**
in layer duration, grouped by whole shards demanded in the first run.
Spark 2's means were within 0.002 ms of Spark 1's in every group.

| Shards read in first visit | Prose visits | Extra ms/visit | Extra ms/prose pass | Code visits | Extra ms/visit | Extra ms/code pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2,636 | 0.082 | 2.62 | 3,998 | 0.066 | 2.25 |
| 1 | 507 | 2.635 | 16.29 | 611 | 2.665 | 13.92 |
| 2 or more | 137 | 5.454 | 9.11 | 71 | 5.201 | 3.16 |

The differences include computation, cache handling, local reads and TP
waits through the end of each layer. The five layers contributing the most
extra time among read-bearing visits accounted for 26% of that time in
prose and 20% in code. The two top-five sets were disjoint.

#### Engineering order

1. **Earn more tokens from the passes the review already pays for.**
   The history index chooses the longest prior suffix, breaking ties by
   recency. For neural-tail extension the engine then checks whether that
   one continuation agrees with the neural prefix. Another prior occurrence
   can agree even when the first one diverges. Shadow a bounded search for
   an agreeing continuation wherever the existing rule declines to extend.
   Use only history available at proposal time. Score its extra candidates
   against subsequently committed tokens, recording proposal source, width,
   and the cost of both target rows and host search. Preserve the existing
   whole-block copy and grammar paths, neural prefix, row budget, rollback
   and target verification. The break-even is concrete. At 3.40 tokens/pass
   for the same answer, the review could afford 4.27 additional ms/pass
   before losing the gain. With unchanged pass cost it would save 43 s.
   Sparse matches in long reasoning stretches or more expensive wide
   passes can erase the benefit. Shadow matches establish coverage. A timed
   completed tool turn establishes the gain.
2. **Shorten the path from one exact miss to an executable shard.**
   Single-shard misses outnumber multi-shard misses 1,118 to 208 in the
   paired capture. Measure demand publication, first submission, last
   required read, native weights ready, routed completion, gate release
   and dependent residual on each rank. If assembly or admission lies after
   I/O on that path, try writing the packed result directly into an eligible
   retained extent and executing there. The existing packed admission can
   copy the prepared shard from execution scratch into the cache. Preserve
   early read submission, independent miss readiness, existing eviction
   choices and readers of the old extent. Fall back to scratch if reserving
   space would delay demand or displace an active reader. Recovering
   0.25 ms per single miss would save 1.55 ms/prose pass and 1.31 ms/code
   pass at the observed frequencies. If the residual instead follows the
   last SSD completion with little intervening work, prioritize avoidance
   of those demanded reads. Read volume alone cannot establish that choice.
3. **Time routed-kernel changes through the FFN residual on both ranks.**
   The long routed tail offers room for an improvement to reach the join.
   The prior packed W4A8 replay is a concrete candidate. Compare it with
   today's five-stage packed W4A16 reader on identical inputs, routes and
   width, including activation quantization, slot handling, the overlapping
   shared expert and the TP fold. A 3.5% saving on a 700 µs routed lane
   would be about 1 ms across 40 layers if both peers deliver it through
   the residual. The historical single-layer result used different activation
   inputs and a different timing boundary. Check ordinary serving for route
   changes, expert reads, acceptance and correct tool completion before
   selecting a backend. A faster rank-local kernel with an unchanged
   downstream residual calls for investigating rank skew or displaced work.

The review's read-bearing fraction remains unknown. The 24K capture also
leaves long-context attention open. At that shape the index-score and
selection kernels occupied about 1.05 and 0.37 ms per pass respectively
on each rank. A short resident four-row continuation at a review-sized
context can distinguish growth in selection and attention through the
output projection from changes in pass width or paging. All comparisons
in this section are engineering diagnostics.

#### Following a single missing shard through the residual

A two-rank Nsight capture followed 31 target verification walks during a
96-token coding continuation. Each rank had 283 single-shard visits among
1,240 layer visits. Five successful grouped file calls requested the 9 MiB
rank-local shard. The other 872 visits issued zero expert reads and 85
issued reads for two or more shards. The profiling configuration reserved
3 GiB of additional headroom. The following intervals are medians across
the same single-shard visits on each rank. The baseline trace used binary
`26d7c7a71215` and the direct-admission trace used `fcbe9ef89310`, both
built from the experiment changes on base `e5cdf17a`.

| Interval, µs | Spark 1 | Spark 2 |
| --- | ---: | ---: |
| GPU route-packet kernel start to first read entry | 150 | 161 |
| First read entry to last required read return | 2,067 | 2,114 |
| Last read return to native scale pack complete | 240 | 223 |
| Missing-expert GPU execution | 259 | 259 |
| Missing-expert execution complete to route gate release | 402 | 262 |
| Gate release through slot reduction, TP fold and FFN residual | 46 | 180 |

The GPU start and end of the packet kernel bracket route publication and
release. On 278 of 283 single-shard visits on each rank, admission copied
the prepared payload into a retained extent. That 9,123,840-byte copy
took a median 66 µs on each rank. The ready lease already marks the packed
scratch valid. The baseline packs once and then copies those bytes. Whole
cache planning, submission and binding publication can also delay release
after the missing expert finishes. Overlap with the other rank matters at
the residual. Summing these per-rank or per-interval medians would lose it.

Mode 2 of `DGPP_EXPERT_DIRECT_NATIVE_ADMISSION` lets a single fully
missing decode expert use its final cache extent. Once all demanded reads
are queued, the engine asks the existing whole-expert planner for the
admission. Fixed load costs make that decision independent of outstanding
read timings. If an aligned extent is available after eviction, packing
writes it directly and the expert kernel reads it there. Extent fences
protect the previous and new GPU readers. The canonical scratch stays
valid for consumers of that representation. Multi-expert jobs, prefill,
learned load costs, projection reads and fragmented extents use their
ordinary execution and retention paths.

The mode-2 capture had the same miss histogram, 31 passes and 65 accepted
predictions. The admission copy disappeared from all 283 single-shard
intervals per rank. Median time from the end of missing-expert computation
to gate release fell from 402 to 14 µs on Spark 1 and from 262 to 15 µs on
Spark 2. From packet start through the dependent FFN residual, the medians
fell from 3.345 to 2.962 ms and from 3.335 to 2.968 ms. The five-read
window still took 2.07 and 2.12 ms respectively in mode 2.

Four uninstrumented service starts ran the same tool call, prose, code,
resident repeats and completed tool exchange in A/B/B/A order. Both ranks
used binary `fcbe9ef89310` and zero swap. Output, acceptance, prefix
attach, expert bytes and rank operation streams were checked. Engine
decode rates below pool generated tokens and scheduler step time within
each cache condition. These are focused concurrency-one diagnostics.

| Two-Spark MXFP4 decode, tok/s | Baseline A1 | Direct B1 | Direct B2 | Baseline A2 |
| --- | ---: | ---: | ---: | ---: |
| Prose and code with required reads | 33.51 | 34.15 | 34.27 | 33.62 |
| Fully resident repeats | 46.63 | 46.64 | 46.49 | 46.57 |

Direct admission improved the read-bearing trials by 1.9% on average.
Cold 24K prefill took 36.4–37.0 seconds across all four starts. The cache
budget and local SSD traffic were the same across configurations.

#### Alternate lookup occurrences

The optional `DGPP_DSV41_LOOKUP_ALTERNATE=shadow|1` examines up to 32
history occurrences when the usual lookup fails to extend the neural
draft. Candidates must agree with the entire neural prefix, fit the
available target rows and have a continuation in the committed history.
The shadow mode compares offered extra positions against subsequent tokens.

An eight-token committed suffix supplied no extra candidates across two
1,536-token review continuations. Counting the three agreeing DSpark
tokens toward that threshold yielded five extensions in each review
shadow, with eight matching positions out of 20 offered. On a completed
82,756-token-context edit, all four offered positions matched. Applying
them still took 50 passes to produce the same checked edit. The capped
review took 576 passes with the extension and 575 without, and the text
diverged. The coding continuation also differed and took 123 versus
117 passes. The directory call took seven in both arms. Lookup extensions
remain opt-in. These workload-specific probe rates do not establish a
same-answer throughput improvement.

#### Packed W4A8 through the two-rank FFN residual

The layer-10 replay used both ranks' local checkpoint shards, four BF16
activation rows and 33 observed top-six route masks. The W4A8 path included
GPU dispatch, input quantization, gate/up, SwiGLU and requantization, down
and ordered weighted combination. The W4A16 path included GPU route
preparation, the selected five-stage b12x reader and DGPP slot reduction.
Both ran the shared expert on a side stream.

An initial rank-1-only graph with uniform routing weights favored b12x on
all 33 masks. W4A8 took a paired median 5.1% longer. The TP2 replay used
the same PyTorch container on both nodes, nonuniform weights, the serving
shared-expert activation stride and block-32 scales. Each graph used a
synchronizing untimed fold before its measurement, the DGPP write-transport
all-reduce, a 20 MiB light range prefetch over a synthetic dense buffer,
and the four-stream FFN residual. Router weights, input activations and
shared-expert weights were synthetic and matched between implementations.
The measured shared branch used 48 blocks. Routing-score computation and
the next layer's consumption of prefetched weights were outside the timer.

| TP2 replay boundary | Route sets favoring W4A8 | Paired median W4A8 time change |
| --- | ---: | ---: |
| One FFN through residual | 30/33 | −1.12% |
| Four successive FFNs, expert preparation through local combination | 32/33 | −1.29% |
| Four successive FFNs, expert preparation through residual | 31/33 | −1.21% |

The four-FFN replay cycled through four successive recorded route masks,
with independent shared weights and prefetch buffers. Each table entry
takes the slower peer per replay, the median across six repetitions for
each backend and the paired change across route sets. The last row saved
9.6 µs per FFN. The advantage existed before communication in that same
replay. The local and TP2 setups differed in several respects, so these
runs do not identify a single cause for the earlier reversal.

The median relative L2 difference at the synthetic residual was 3.2%.
At 40 similar target layers, 9.6 µs per layer would save about 0.38 ms
per verification pass before any routing or acceptance changes. The
W4A8 reader addresses 128-column tile-major weights and tiled scale codes.
DGPP's cache publishes b12x-swizzled payloads and scale words. Serving
W4A8 within the existing budget needs a common expert layout across
prefill, verification and paging, or a reader that consumes the existing
cache addresses. Whole-model throughput, acceptance and tool quality with
that arithmetic remain open. The serving configuration keeps b12x.

#### FP8 verification directly from the serving cache

`DGPP_MX_NATIVE_VERIFY=1` enables mixed FP8 × FP4 execution for two through
eight rows in the packed MXFP4 target path with projection splitting off.
Each layer quantizes the hidden rows once, before it publishes demand.
The captured resident wave and subsequent miss waves share those codes and
block-32 scales. Gate/up reads the prepared 4.125-bit cache, decodes the scale
nibbles and arranges FP4 register operands for the native multiply. Its
SwiGLU epilogue writes scaled FP8 directly. Down writes unweighted FP32 into
the original routing slots. The shared expert, ordered combination and TP2
fold keep their existing scheduling and arithmetic. Both buffers reuse b12x
scratch and the reader uses the existing SSD and resident layouts.

The preceding replay suggested about 0.38 ms per target pass if its advantage
transferred to the serving layout and FP32 output. A C1 diagnostic compared
both settings on one binary built from `57565632` plus this implementation
(SHA-256 `01cd14f70efbb7f5333dfba739468d1534ede8b0304ca4b24e95f52c6b119c11`).
Both ranks had zero process swap and matched operation streams within each
run. Two warm 160-token repeats per workload read zero expert bytes on both
ranks. Median four-row verification went from 53.90 to 55.93 ms on prose
and 53.48 to 55.84 ms on code. Accepted predictions per round increased
from 1.69 to 1.84 and from 1.82 to 1.91 respectively. Engine decode went
from 45.25 to 45.15 tokens/s on prose and 46.63 to 46.81 on code.
Both versions completed the directory tool exchange. The capped continuations
differed between versions. The single 24,292-token cold prefill took
36.54 and 36.51 seconds respectively.

The difference was already visible before the TP fold. On seven identical
four-row route sets using the rank-1 layer-10 weights, the native routed
chain took a paired median 2.4% longer than b12x and won two sets. Four
copy stages took 9.7% longer than b12x and won none. A separate graph-node
capture of the two-stage version averaged 1.8 µs quantizing the input,
476 µs for gate/up through SwiGLU and 238 µs for down, against 686 µs
for fused b12x. A masked two-wave replay reproduced the single-wave native
outputs bit for bit. The two-stage path remains opt-in and the Sparks run
b12x for verification.

#### Where the four-row FP8 verification time goes

On Spark 1, a CUDA graph replay compared FlashInfer 0.7.4's grouped W4A8
M16 kernel with DGPP's packed W4A16 reader using layer-10 weights, identical
synthetic activations and router weights, and recorded four-row top-six routes.
For a route with 16 distinct experts, ten profiled replays gave median fused
kernel times of 685 µs for W4A8 and 596 µs for W4A16. The two W4A8 setup
kernels took about 0.7 µs each. DGPP's packet and sum took about 1.5 and
1.7 µs. Both paths had all weights resident.

A separate Nsight Compute capture of the two fused kernels on that route
counted 1,105,920 tensor-pipe instructions each. DGPP puts eight token
positions and 16 output channels in its K16 multiply. The grouped W4A8
kernel uses 16 token positions and eight output channels at K32. With
at most four live tokens per expert, each instruction covers 256 distinct
weights in either orientation. The FP8 kernel executed 16.4 million total
warp instructions versus 35.3 million for W4A16. L2 read-sector requests
were 5.11 versus 4.76 million, and eligible warps per active scheduler
cycle were 0.05 versus 0.22. These counters localize a work-delivery
difference without assigning a wall-time percentage to each stall.

A separate replay on Spark 2 held the weight layout at 4.125 bits per
weight and used DGPP's native FP8 path. Copying the packed weight scales
asynchronously into shared memory saved a paired median 0.8% on 15 route
sets. Also marking consumed weight lines for early L2 eviction saved 4.4%
against the original FP8 path and won all 15. The combination beat W4A16
by a paired median 2.1% and won 13 sets. A second run measured a 1.5%
advantage and 12 wins. Both changes preserve the original FP8 outputs
bit for bit. The verification path uses both.

A diagnostic also transposed the FP8 operands, placing the weights in the
16-row operand, to halve the main loop's MMA count. It rearranged the
accumulators in shared memory for the existing epilogue. Output bits
matched. Its incremental median saving was 0.23%, with eight wins in 15
route sets. This measures the transpose including that rearrangement.

A focused C1 serving comparison used one binary built from `f5695755`
with the scale and retention changes (SHA-256
`8c9154896bac0cf94da0039418bb5f16a5cac847e7b03c3d41b73ddd83881902`).
Each setting completed the directory tool exchange and four warm 160-token
continuations per workload. Both ranks had zero process swap at startup,
matching operation streams within each setting and zero warm expert reads.
The 24,292-token cold tool prompt took 36.58 s with W4A16 and 36.57 s with
native FP8, with zero cached tokens.

| Workload | W4A16 engine decode, tok/s | FP8 engine decode, tok/s | W4A16 / FP8 median verification, ms | W4A16 / FP8 accepted drafts per round |
| --- | ---: | ---: | ---: | ---: |
| Prose | 44.64 | 45.98 | 54.04 / 54.90 | 1.69 / 1.84 |
| Code | 47.02 | 47.73 | 53.56 / 54.61 | 1.82 / 1.91 |

The FP8 continuations differed and accepted more proposals. Full target
verification still took longer at this width. The change is available on
the opt-in FP8 verification path. The normal service uses W4A16.

#### Tile occupancy and operand delivery elsewhere in the MXFP4 model

The TP2 deployment uses several different small-row implementations. A long
CuTe inline-assembly wrapper can emit one matrix multiply. Count live rows,
distinct weights per instruction and instructions in the generated kernel
before using source length or nominal arithmetic throughput to explain time.

| Consumer | What occupies the tile or consumes the weights |
| --- | --- |
| Ordinary query, KV, Engram and attention output projections | The small-row BF16 MMA has 16 token positions and eight output channels. Four target rows occupy one quarter of its token positions. The staging code reads only live activation rows. The rank-local weights still have to pass through the kernel. Engram table gathers are a separate operation from its projection. |
| Native attention output projection `wo_a` | Sixteen output channels occupy A and up to eight tokens occupy B. The four-row case already has the weight-major orientation. The kernel streams bulk weight tiles, prefetches future weights and combines two K partials. |
| Shared expert | The FP8 gate/up/SwiGLU and down kernels reuse a weight across a short run of tokens on the side stream. Four tokens fit their four-row run. A partial final run can repeat its last activation. |
| DSpark and target heads | The MXFP8 draft head uses the small-row GEMV with E8M0 weight scales. The target uses its lossless packed BF12 companion. Both can have unused token positions. The Markov bias and candidate rescoring use different reductions. |
| Draft routed experts | The FP4 slot kernels execute token/expert assignments separately. If two draft tokens choose the same expert, they can fetch and decode the same weights separately. The target b12x packet groups assignments by expert. |
| Attention and index scoring | Listed attention tiles query heads against selected cache entries. The prefill scorer tiles 32 index heads against entries. The decode scorer stages four index keys ahead. Relevant tails depend on heads and visible entries. |
| Routing, residuals, slot combination, expert service and TP reduction | The small-row router computes dot products and selects expert IDs. Slot sums, residual updates, cache service and the rank collective have different dependencies from an expert projection. |

A saved two-rank trace used the deployed binary `fcbe9ef89310`, with extra
profiling headroom and both hits and misses. Within 31 target spans, the
ordinary `wo_b` kernel ran alone for 4.03–4.09 ms per pass across ranks.
The corresponding intervals were 2.98 ms for `wo_a`, 1.46–1.50 ms for query
expansion and 1.07 ms for CSA index scores. Shared gate/up and down together
occupied 5.36–5.40 ms per pass and ran alone for only 0.035–0.036 ms. These
intervals include profiler overhead. Overlapped work can still contend for
bandwidth. The route-packet kernel was the sole scheduled GPU activity for
26.1–26.8 ms per pass in this read-bearing capture. On a miss it can be
waiting for the host to release it while local SSD reads are in progress.
Across the same recording there were 96 calls to each FP4 slot projection
per rank. Gate/up averaged 328–334 µs and down 159–161 µs per call. The trace
does not record the draft IDs needed to count repeated weights across slots.

Two recorded 4,096-token top-six routing patterns supplied 24,576 assignments
each. After the existing empty-16-row-slab skip, the least- and most-skewed
layers had 27,408 and 27,776 physical row positions respectively. A Spark
replay used synthetic packed-nibble weights and compared the outputs with
the incumbent for the same routes and weights.

| Change | Result in the focused replay |
| --- | --- |
| Copy packed weight scales to shared memory and extract nibbles in the MMA loop | Full-layer gate/up took 4.5–5.8% longer and down took 47–56% longer. The existing prefill path expands a pair of scales during staging and reuses the expanded bytes in the multiply loop. |
| Give reused activation lines high L2 retention | Full-layer gate/up took 3.1–3.9% less time. The four 24-expert gate/up slices saved 0.3–1.3%. Down had mixed results. |
| Build a compact list of live 128-row tiles, including the list producer in the timing | On the most-skewed layer the down projection saved 7.4%. On the least-skewed layer it saved 1.3%. The smaller 24-expert down slices took 0.3–1.0% longer. |
| Give ordinary dense verification activations high L2 retention | The 40-layer `wo_a → wo_b` producer/consumer pair took 169.62 µs per layer with the original policy and 169.96 µs with the additional hint. Query, paired query/KV, index and Engram shapes had mixed results. |
| Skip empty 16-row multiplies inside the dense 128-row prefill tile | At 26 input rows the change cost 0.8% on `wo_b` and saved 0.5% on query expansion. At 282 rows it saved about 1.0% and 0.6% respectively. Running the same predicate at 4,096 full rows cost 8.4% on `wo_b`. |
| Put 16 output channels in the `wo_b` MMA and retain the two original K halves | In a 40-layer handoff replay the ordinary pair took 170.25 µs per layer. The transposed pair took 183.79 µs with 256-byte weight copies and 163.36 µs with 512-byte copies. All four-row BF16 outputs matched. |

The low-retention 16-byte `cp.async` used successfully by the four-row
routed verification kernel raised CUDA error 715 when transplanted into
the dense and prefill kernels. Compute Sanitizer located both faults at
the candidate weight-copy instruction. The activation-retention results
above use a separate L2 prefetch instruction. They do not measure a
successful low-retention weight copy in either of those kernels.

The transposed 512-byte `wo_b` passed the projection checks at widths one
through eight, including standalone-row comparisons. A two-Spark C1 screen
used binary `0eb361b41c19` built on `f5695755`. It exercised the ordinary
and transposed exact paths through the same directory tool exchange and
four warm 160-token continuations each of prose and code. Both ranks had
zero process swap, matching operation streams within each run and zero
expert reads on the measured warm continuations. The output and acceptance
matched between modes.

| Warm continuation | Ordinary / transposed median four-row target pass | Ordinary / transposed engine decode |
| --- | ---: | ---: |
| Prose | 53.86 / 54.10 ms | 45.32 / 45.18 tok/s |
| Code | 53.79 / 53.55 ms | 46.79 / 46.86 tok/s |

The isolated handoff saving did not reproduce consistently across complete
target passes. The transposed implementation is available in the existing
`DGPP_DSV41_MX_WOB_DECODE=exact` mode. Production uses ordinary `wo_b`.

For prefill, five fresh starts processed the same 24,292-token tool prompt
seven times each, with prefix reuse disabled. The first request loaded
expert weights and the second was the first repeat. The medians below use
requests three through seven. Every measured request returned the expected
tool call, had zero cached prompt tokens and issued zero expert reads on
both ranks. The ranks had zero process swap and matching operation streams
within each start.

| Prefill setting, in run order | Median warm full prefill | Binary SHA-256 prefix |
| --- | ---: | --- |
| Original | 10.314 s | `8c9154896bac` |
| High-retention gate/up activations | 10.293 s | `217f33aba285` |
| High-retention gate/up plus compact down on highly skewed waves | 10.280 s | `5de9444f0554` |
| High-retention gate/up activations | 10.319 s | `0eb361b41c19` |
| Original | 10.371 s | `8c9154896bac` |

The gate/up hint saved 21 ms in the first comparison and 53 ms in reverse
order. Both ranks selected compact down in the combined run. Its single
start was 12–39 ms faster than the two gate/up-only starts. The original
starts varied by 57 ms, so this screen does not establish the incremental
serving gain from compaction. Cold first-request prefill ranged from 34.59
to 34.76 s.

The prefill code keeps the hint in the paired 128-row, two-stage gate/up
kernel. Native 128-row down can reuse the existing tile-list scratch when
the known rectangular tile count is at least eight times the upper bound
for a compact list. This limits list construction to the skewed waves and
adds no host synchronization or persistent storage. The final build passed
the canonical, prepared, chunk and graph tests on GB10 with both the
128-row and 64-row configurations. These are C1 engineering comparisons.

## DSpark draft experts on two Sparks

At one request the draft proposes from a bidirectional block of five positions.
Each of its three layers selects three experts per position. A diagnostic
capture of prose and code-review commentary found the same 15 route IDs on both ranks at every
layer. Across 95 rounds with resident per-layer tables, the mean distinct
expert counts were 9.72, 8.28 and 5.89 in layer order. In the third layer
87 expert groups served all five positions. Each rank owns a different
intermediate-dimension slice of those same experts.

The slot GEMV sorted the assignments by expert, so repeated reads could
already hit L2. A first candidate paired repeated assignments inside the
dot product and retained its FP32 accumulation order. With the observed
routes and synthetic weights, the median gate/up plus down time fell from
about 396 to 380 µs per layer. In matched serving, median draft time changed
by +0.014 ms on prose and −0.011 ms on the code review. This pair implementation was
used for the comparison only.

The tensor-core version builds one GPU work item per distinct expert. A
16-channel tile reads contiguous pieces of the canonical MXFP4 weight rows
and applies the scaled BF16 weights to every selected position. Gate/up and
SwiGLU share a launch. Down reads each position's own SwiGLU row and writes
its FP32 result directly to its original slot. The existing ordered weighted
sum, shared-expert side stream and CUDA graph replay still apply. The
tensor-core reduction changes the order of FP32 accumulation.

The direct BF16 tensor-core prototype took about 560 µs for both projections.
Staging contiguous weights in shared memory brought that to about 361 µs.
An FP8-activation variant took about 354 µs. On the replay inputs, the
relative RMS difference in routed down outputs against slot GEMV was
0.0074% with staged BF16 and 4.70% with FP8. Serving uses BF16 activations.
The predicted exposed saving for the routed change was 0.1–0.2 ms per
three-layer speculative pass.

A two-rank graph-node capture compared 96 calls per projection per rank
on a warm code-review response. Both runs issued zero expert reads and
accepted 65 predictions over 31 verification passes. On rank 0, gate/up
fell from 328.5 to 320.7 µs and down from 158.4 to 138.5 µs. On rank 1,
gate/up fell from 336.8 to 328.8 µs and down from 162.3 to 139.0 µs. From
gate/up start through the weighted sum, the time fell from 490.1 to
462.1 µs and from 502.3 to 470.6 µs respectively. The shared lane finished
before the routed lane. Through the following TP write, the savings were
32.5 and 28.7 µs per layer. These overlapping rank intervals describe
one pass. The new gate/up and down used 39 and 40 registers per thread
and the trace reported zero local-memory bytes per thread.

With timing enabled on the same binary (`166537e5b657`, based on
`f5695755` plus the local prefill and draft changes), four warm 160-token
continuations per workload gave median draft times of 5.412 → 5.243 ms
on prose and 5.457 → 5.317 ms on the code review. The mean engine decode rates
weighted by decode time were 45.27 → 45.49 and 46.73 → 46.93 tok/s.
Median target verification on rank 0 took 53.89 → 53.88 ms on prose
and 53.58 → 53.61 ms on the code review. A 0.15 ms saving in the proposal therefore
represents roughly 0.25% of the combined draft and target time.
A separate build also moved the FP8 shared expert to a paired dense
gate/up and a fused SwiGLU/down. Its median draft times were 5.236 and
5.295 ms. Its complete engine rates of 45.18 and 46.84 tok/s gave no
incremental serving gain, so the selected build keeps the original shared
lane. In each case the directory tool call, tool reply, greedy text,
acceptance and measured warm expert reads matched.

With ordinary production timing, the previous serving binary
(`9898cbc4ea81`) and the first routed tensor-core build (`3a5e4ad10b4a`)
gave 45.24 → 45.01 tok/s on prose and 46.75 → 46.87 tok/s on the code review.
These C1 engine rates cover four warm 160-token continuations per workload.
Cold prefill for the 24,292-token tool request took 36.750 → 36.618 s
on one fresh start per binary. The direction of the prose result changed
between this comparison and the instrumented run.

The final draft kernel also handles the upper finite E8M0 exponents
directly in BF16. The older slot GEMV folds a factor of 16,384 into
the scale, which can overflow for scale bytes 241–254 before the
multiply by the weight code. The graph replay regression uses a group
of zero weight codes at scale 254 and compares against the same zeros
at unit scale. It also changes the routes and poisons the output slots
between replays. The test passed on GB10.

The corrected production binary (`d0467c785dd8`, based on `f5695755`
with the local prefill and draft changes) ran once with the draft switch
off and once with it on, with ordinary production timing and lookup tail
four. Each start served the same directory tool exchange, a first prose and
code-review response, then eight warm 160-token continuations per workload.

| Warm C1 engine decode | Switch off | Switch on | Change |
| --- | ---: | ---: | ---: |
| Prose | 45.061 tok/s | 45.133 tok/s | +0.16% |
| Code-review commentary | 46.901 tok/s | 46.865 tok/s | −0.08% |

The observed request ranges overlapped in both workloads. The tool call,
reply, all generated text, acceptance counts and expert-read bytes matched.
Both ranks had zero process swap, zero expert reads in every measured warm
continuation, and matching operation streams within each run. Cold prefill
took 36.495 s with the switch off and 36.671 s with it on. The cold tool
call and follow-up reply together took 38.551 and 38.708 s wall time.
Each cold figure is a single observation. This C1 comparison establishes
a faster routed draft stage with inconclusive whole-model throughput.
Production on both Sparks uses the corrected binary with the switch on.

### Draft acceptance on generated code

The 46.865 tok/s code-review response above reached its 160-token limit
while explaining eviction. It contained no implementation. The same
deployed binary served two requests for executable Python using the
same tool-enabled conversation prefix, greedy decoding, neural depth
three and lookup tail four. Both implementations ran and passed functional
checks. The LRU implementation also reproduced the earlier checked
response and its 137 accepted drafts in 52 passes.

| Warm C1 output | Output tokens | Accepted drafts / verification passes | Accepted drafts per pass | Engine decode |
| --- | ---: | ---: | ---: | ---: |
| C++/CUDA investigation prose, repeated after the coding requests | 160 | 100 / 59 | 1.69 | 45.40 tok/s |
| Python cache-review commentary, preceding eight repeats | 160 each | 104 / 57 each | 1.82 | 46.86 tok/s |
| Python LRU implementation | 188 | 137 / 52 | 2.63 | 59.78 tok/s |
| Python interval-merging implementation | 120 | 89 / 30 | 2.97 | 65.97 tok/s |

Each reported warm request had zero expert reads and zero process swap on
both ranks. Operation streams matched between ranks. All accepted drafts
were in the first three positions. Interval merging accepted all three
on 29 of 30 passes. The first LRU and interval requests issued 5.72 and
5.09 GB of expert reads per rank, respectively, and decoded at 45.11 and
43.56 tok/s with the same acceptance as their warm repeats. These code
rates each describe one warm completion.

### Cache use during four-row verification

The two-Spark experiment varies three changes independently. Its control
is the five-position BF16 draft expert, packed target expert cache and
20 MiB boundary prefetch. The three predictions use local durations on
the slower rank. Summing the two ranks would count the same TP work twice.

* **FFN prefetch.** Omit the shared expert's down weights from the target
  attention-to-FFN prefetch window. Keep gate/up, the router and norm, the
  next-attention window, and concurrent shared-expert execution. In the
  preceding trace, the prefetch ran alongside the routed kernel for a
  median 60–63 µs. Saving 5–10 µs at the dependent residual would recover
  0.2–0.4 ms across 40 layers. The shared expert finishing later can
  absorb that saving.
* **Index scoring.** Let two verification queries reuse a staged physical
  key and its FP8 expansion. Keep each query's visibility, candidate list,
  ranking, and ordered FP32 arithmetic. Distinct keys use separate dots.
  The four-row scorer took about 1.07 ms per target pass in the preceding
  24K trace. A 10% saving through selection would recover about 0.1 ms.
  Additional registers and dissimilar candidate lists can erase the gain.
* **Draft reduction.** Pad the shared FP32 partials to 20 floats per
  token. The original 16-float pitch puts four warp lanes on one bank per
  scalar store. Padding distributes those stores across 32 banks. These
  stores run once per tile after the entire weight loop. Even a 2 µs
  saving on each projection would recover only 0.012 ms per three-layer
  draft pass. A change in the projection's register allocation or in the
  subsequent shared reads can exceed the direct saving.

Both Spark traces report 24 MiB of L2, 48 SMs and 100 KiB of programmable
shared memory per SM. The serving experiment's 98.27 GiB expert streaming
budget on each rank includes its CUDA-allocated resident pool and staging
resources. A resident expert still has to reach the GPU execution units.
At 8.70 MiB per packed shard, one top-six row names 52.2 MiB per rank.
The earlier 34-call replay averaged 153.1 MiB of distinct expert payload
per four-row layer visit. Weight reuse across the rows assigned to an
expert is therefore most valuable while its tile is in shared memory or
registers. The 20 MiB graph prefetch window sets a cap on bytes requested
at a boundary. It provides no reservation in L2.

A checkpoint sample tested whether a smaller fixed codebook could save
more expert traffic. It covers 2,359,296 FP4 weight codes from gate, up
and down in layers 1, 19 and 37, experts 0 and 233. Each sample is a
64 KiB interior slice of the original projection at checkpoint revision
`08c8657f02291e11b6f6b63e0e16014f8e748518`. The seven most common
codes accounted for 57.8% of weights. Only 0.17% of 32-weight groups
used eight or fewer distinct codes. The pooled single-symbol entropy
was 3.896 bits per code, giving an ideal saving of 0.104 bits per weight
for that distribution before decoder overhead. Schemes that exploit
correlations between neighboring weights have a different bound.

Layer 20 provides a shorter reuse interval. It selects 2,048 candidate
blocks of eight entries, then selects 512 entries using the same query,
index keys and scales. The ordinary decode scorer keeps each block maximum
and recomputes the individual dots for the selected blocks. In the preceding
24K-context trace, the repeated scoring kernel averaged 168.6 and 166.8 µs
on the two ranks. The following selection averaged 51.7 and 50.8 µs and
would still be required. Layers 24, 28, 32 and 36 share the candidate IDs
and key storage with layer 20 but each projects a new query.

Saving one FP32 score per visible entry per verification row takes 384 KiB
at 24,576 entries, 2 MiB at 131,072 and 16 MiB at 1,048,576. The hardware
comparison must include the additional writes during the full scan, the
gather from the winning blocks, the newest complete or partial block and
the next exact selector. The four-row standalone replay uses this temporary
FP32 data only on the candidate-source layer above the candidate threshold.

The replay on Spark 2 used four queries, shuffled physical pages, the
checkpoint's 2,048 candidate blocks of eight entries and its final top 512.
Both implementations paired queries when their physical keys matched. Each
timing included candidate scoring, candidate selection, listed scoring or
gather, and final selection in one replayed graph. The two run orders
agreed with the independent oracle on every candidate ID, final ID and
count, including the forced latest complete block and newest partial block.

| Context entries | Rescore selected entries | Save and gather scores | Time saved per layer-20 visit |
| ---: | ---: | ---: | ---: |
| 24,576 | 530.9 µs | 361.0 µs | 169.9 µs |
| 131,072 | 1,316.2 µs | 1,176.1 µs | 140.1 µs |
| 262,144 | 2,304.2 µs | 2,190.9 µs | 113.3 µs |

These are the means of the two warm-run medians, each taken over 18
iterations. Evicting L2 before each iteration gave savings of 174.0,
147.5 and 111.1 µs respectively. Saving scores adds a write for every
visible entry, while the second scan it removes is bounded by 16,384
selected complete-block entries plus the newest tail. Only layer 20 can
reuse the score values. At 24K the predicted saving is about 0.17 ms per
target pass before any change in the timing of subsequent attention or
communication. Whole-model speed and the crossover at longer contexts
remain unmeasured for score reuse.

The ordinary-serving comparison used binary SHA-256
`72e71ed2f32ab92ef1b8c49bd6fec00b57a744092ac4b396b6564edc15b6526e`
built on `f5695755` with the local cache changes. Each start served
the same directory tool exchange, investigation prose, executable Python
LRU and interval-merging requests. The four measured warm repeats per
workload matched greedy text and accepted drafts, had zero expert reads
and zero process swap on both ranks. Rank operation streams matched within
each start. The following engineering comparison is at concurrency one.

| Cache change | Prose decode tok/s | Python LRU decode tok/s | Python intervals decode tok/s |
| --- | ---: | ---: | ---: |
| Control, first start | 45.39 | 59.55 | 65.51 |
| Pair index queries | 45.32 | 59.43 | 65.35 |
| Omit shared-down prefetch | 45.14 | 59.30 | 65.32 |
| Pad draft partials | 45.25 | 59.24 | 65.06 |
| All three | 45.21 | 59.36 | 65.28 |
| Pad and pair | 45.18 | 59.30 | 65.22 |
| Omit and pair | 45.16 | 59.27 | 65.21 |
| Pad and omit | 45.18 | 59.30 | 65.32 |
| Control, last start | 45.22 | 59.52 | 65.49 |

The two controls took 8.460 and 8.475 seconds of engine decode for one
mean completion of each workload. Pairing alone took 8.475 seconds.
The other configurations took 8.491–8.501 seconds. The 24,292-token cold
tool prefill took 36.35–36.61 seconds, with one observation per start.
These trials support retaining the original 24K serving configuration.

On 288 saved draft routes the 16- and 20-float partial pitches produced
bit-identical gate/up and down outputs. Median gate-through-down times
were 380.23 and 380.51 µs respectively over 16 alternating timing rounds.
The 20-float pitch removes a four-way store collision, but when both token
rows contribute, the following scalar reads use four banks twice per
warp. The 16-float pitch gives one word per bank on those reads.

The two-rank graph-node captures used the same 96-token warm commentary
request, 31 verification passes and zero expert reads. The diagnostic
reserved 2 GiB per rank from the expert budget for profiling. Across 1,240
target layer visits per rank, omitting shared-down prefetch reduced its
mean overlap with the routed kernel from 60.0 to 1.7 µs on rank 0 and
52.2 to 1.9 µs on rank 1. The mean routed-start to FFN-residual-end
interval changed from 765.0 to 766.9 µs and from 763.5 to 766.8 µs
respectively. Shortening the prefetch produced no saving at that dependency.
With draft padding, gate/up start through the following TP write averaged
504.5 and 510.8 µs, against 498.2 and 499.1 µs for the control. Each mean
covers 96 draft layer calls per rank on this request. The production service
was restored with binary `d0467c785dd8` and zero process swap on both ranks.

Pairing behaved differently at the two kinds of index scan. In layer 20
the mean full-scan-start to candidate-selection-end interval fell from
335.1 to 296.4 µs on rank 0 and from 333.1 to 295.6 µs on rank 1.
For the immediately following scan over selected blocks the same interval
rose from 220.5 to 233.7 µs and from 219.7 to 233.7 µs. The four later
reindex layers each rose from about 225 to 242 µs on both ranks. Pairing
can always reuse common physical entries during the full scan. The listed
path requires the same physical entry at the same list ordinal for the
paired dot. It carries two sets of state when the lists differ. The listed
kernel went from 56 to 92 registers per thread and from 8,320 to 16,640
shared bytes per block, with zero thread-local bytes in both traces.
The relative contributions of register pressure and matching addresses
remain unmeasured.

#### Reuse the candidate-source layer's scores

Layer 20 now has two independent options for four-row verification.
`DGPP_CSA2_SOURCE_PAIR` stages a matching physical index key once for a
pair of queries during the full scan. The following four reindex layers
keep their single-query scorer. `DGPP_CSA2_SOURCE_REUSE` saves the
original FP32 score for each entry and gathers the selected scores at the
next kernel in the same graph. Each row uses its own visibility, page
table and query. Short rows that keep every candidate block still dot
the selected entries. A newest partial block contributes its scores to
final selection without becoming a complete candidate block.

The four rows reuse the prefill key-gather scratch while decode owns it.
There is no extra persistent allocation, launch or host decision per
pass. The gathered scores live across one candidate selector. At 24K the
predicted critical-path saving was about 0.19 ms once per target pass.
For the prose, LRU and interval completions, 141 target passes together
would save about 27 ms, or 0.32% of their combined engine decode time.

The first implementation saved scores at every supported length. The
table gives the mean of two warm graph-replay medians on Spark 2 in µs,
including both scoring stages and both selectors. The four-way comparison
used the same GPU binary with exact candidate and final selections.

| Visible entries | Ordinary scans | Pair full scan | Save scores | Both |
| ---: | ---: | ---: | ---: | ---: |
| 24,576 | 545 | 510 | 394 | 355 |
| 131,072 | 1,460 | 1,278 | 1,349 | 1,158 |
| 262,144 | 2,593 | 2,214 | 2,530 | 2,152 |
| 1,048,576 | 9,817 | 8,342 | 9,875 | 8,398 |

At a million entries the following selection still visits at most
16,384 complete-block entries plus the partial tail per row. Writing
16 MiB for four queries took longer than rescoring the selected entries
in both run orders. This motivated a per-row bound on saving scores.

On the uncapped build `6dee188ab525`, two 24K control starts averaged
8.476 s of engine decode for one completion of each of the three tasks.
Pairing alone took 8.464 s, saving scores alone took 8.460 s, and the
two combined starts averaged 8.451 s. Each start used five read-free
repeats per task. The shipping binary `d0467c785dd8` took 8.478 s.
The combined result saved 24.7 ms against the same-build controls.

The first bound at 524,288 entries carried score-storage predicates
through the inner loop even above the cutoff. At 1,048,576, it took
8.691 ms against 8.242 ms for the dedicated paired scan. The final build
places the decision ahead of that loop, uses the lean paired scan when
both rows exceed the bound, and saves scores through 262,144 entries.
Mixed-width pairs check each row independently. Four rows now write at
most 4 MiB of scores into existing scratch.

| Visible entries | Dedicated paired scan | Final bounded path | Unbounded score reuse |
| ---: | ---: | ---: | ---: |
| 24,576 | 507 µs | 357 µs | 355 µs |
| 262,144 | 2,209 µs | 2,182 µs | 2,150 µs |
| 393,216 | 3,170 µs | 3,178 µs | 3,170 µs |
| 524,288 | 4,193 µs | 4,194 µs | 4,234 µs |
| 786,432 | 6,196 µs | 6,264 µs | 6,310 µs |
| 1,048,576 | 8,166 µs | 8,289 µs | 8,404 µs |

Each cell averages warm medians from two opposite run orders. The last
column uses the earlier unbounded binary. At one million entries the
bounded kernel still costs 0.123 ms more than the dedicated paired
version. The additional dispatch shares a compiled kernel with the
short-row path. Its residual cost has not been attributed to a particular
instruction or cache level. Long-width figures here cover the selectors.

In the two-rank graph-node capture of the bounded build, the second
score kernel took 167 and 169 µs in the control and the gather took
4.6 µs on each rank. From the beginning of source scoring through final
selection, the two rank-local means fell from 547/551 to 359/362 µs.
Through attention finish they fell from 608/613 to 421/427 µs. Through
the attention residual they fell from 843/839 to 650/642 µs. The four
later listed selectors stayed near 219–223 µs apiece.

These means compare the first 14 complete target passes of the same
96-token warm request on both ranks. Nsight recorded only that prefix on
rank 0 of the optimized request after reporting low temporary disk space.
Both requests completed 31 passes with 65 accepted drafts and zero expert
reads on either rank. Across all 31 passes on rank 1 the residual interval
fell from 846 to 651 µs. Across the matched 14 passes, the larger rank-local
embedding-through-target-head interval averaged 56.75 ms in the control
and 56.65 ms with both changes. Routed b12x kernels occupied approximately
29 ms per pass on each rank. Those durations include overlap with the
shared expert and other streams.

The final C1 serving comparison used source base `f5695755` with the
working-tree changes and binary SHA-256
`b81fb0e77794994bc5f06ed1abe195ecef5f4a4dfb97166f6bd534d5248a9ef0`.
It bracketed a same-binary control with two enabled starts, following
the comparison against the previous production binary. Each start
served a completed tool exchange, the prose continuation, and both
functionally checked Python completions. Each throughput below divides
total engine decode tokens by total engine decode time over the five
read-free repeats per task and start.

| Configuration | Prose tok/s | Python LRU tok/s | Python intervals tok/s | Decode time for one mean completion of each |
| --- | ---: | ---: | ---: | ---: |
| Previous production | 45.218 | 59.484 | 65.444 | 8.478 s |
| Final binary, both changes off | 44.932 | 59.409 | 65.398 | 8.506 s |
| Final binary, both on, two starts | 45.240 | 59.589 | 65.741 | 8.463 s |

The enabled starts took 8.459 and 8.467 s. The observed saving averaged
15.5 ms (0.18%) against previous production and 43.1 ms (0.51%) against
the final binary with the switches off. The 27 ms predicted from kernel
replay falls between these estimates. Small changes in the rest of
verification affect the whole-request result. Greedy outputs and
accepted drafts matched across configurations. Both ranks had zero
process swap and matching operation streams. The 24,292-token tool
prompt with zero cached tokens took 36.490 s on previous production,
36.605 s in the final control, and 36.490 and 36.643 s with both changes.

On the 82,756-token edit all configurations returned the exact corrected
fixture, with 325 accepted drafts in 50 passes. The first edit in each
start reused 24,320 prompt tokens and read 35.49 GiB of experts per rank.
It took 39.67 s wall time in both final configurations. The read-free
repeats took 4.719/4.724 s in the final control and 4.710/4.726 s with
both changes. The comparison is inconclusive for this edit. The 1M
measurement covers only index selection. These scoped trials cover
concurrency one.

The two-Spark MXFP4 production service uses the bounded build with both
source options enabled. After restart it completed the directory tool call
and the reply on its normal endpoint. Both rank binaries matched the
measured hash and both processes reported zero swap.

### Decode score tiles and neural draft width

The 4,480 saved four-row verification layer calls contained 24 assignments
and a mean of 17.57 distinct experts. Across calls, 58,280 expert groups
had one assignment, 13,488 had two, 5,448 had three and 1,480 had four.
All uses of one expert therefore fit a single eight-slot b12x route block.
Its CTAs partition that block by output channels and, for a split-K tail,
by K range. This establishes grouping at the route level. Physical cache
line fetches by those CTAs were not measured.

The ranking kernels have a different reuse pattern. Every head of a query
dots the same 128-dimensional key, and all keys share that query. In an
ordered scalar dot the finite FP8 operands have exact FP32 products, so
a fused multiply-add can replace the separate multiply and add. A warp
can also use one converted query fragment for four independent entries.
A third implementation gives a block 32 heads and 128 entries and uses
four E4M3 tensor-core K steps, following the existing prefill scorer.
The decode version applies the request's page table, writes radix keys in
candidate-pool order, and handles the newest complete and partial blocks.
Tensor-core accumulation can change the last bits of close scores.

Each cell below is the mean of two reverse-order warm graph-replay
medians at 24,576 entries on Spark 2. The listed column includes entry
selection. The source column includes scoring, candidate selection, the
score gather and final selection.

| Scoring implementation | One later listed stage | Source layer |
| --- | ---: | ---: |
| Production | 223.6 µs | 359.1 µs |
| Scalar FMA | 202.7 µs | 340.1 µs |
| Scalar FMA and four-key query reuse | 171.7 µs | 339.4 µs |
| Tensor-core listed stages | 76.4 µs | 339.9 µs |
| Tensor-core source and listed stages | 76.4 µs | 203.2 µs |

The prediction for all five sites together is 0.745 ms per four-row
target verification at 24K, 1.11 ms at 82,756 entries and 1.89 ms at
262,144 entries. The selection replay checks IDs against scalar scoring
and independent host sorting. All 15 CSA2 GPU tests passed on each of
the four candidate builds with and without source pairing. These checks
include mixed request tables, ties, inactive rows and graph replay.

### Work distribution and the start of a verification pass

In TP2 both GPUs execute the same routed expert IDs. Each owns half the
intermediate channels, half the attention heads and half the Engram heads.
Rank 0 additionally runs the HTTP service, tokenizer and journal writer.
Rank 1 follows the journal and runs its own scheduler.

During a 1,536-token code review on the MXFP4 build `b8f64298050a`, each
rank executed 420,432 expert groups and read 43.33 GiB from its expert
image. In a synchronized 33-second decode sample of that request, each
server process read 17.19 GiB. The GPUs reported 95.7% and 95.2% busy and
50.2 W and 44.8 W respectively. CPU time per elapsed second was 2.89
and 2.85 seconds. GPU busy time includes polling inside a collective.

A projection replay on both machines removed HTTP, the journal and TP
collectives from the comparison. Both GPUs ran the same four-row attention
projection fixture 18 times. The median of its per-run medians was 75.99 µs
on Spark 1 and 77.14 µs on Spark 2. Among samples above 2 GHz, mean reported
power was 25.79 and 23.19 W at mean SM clocks of 2.480 and 2.486 GHz.
The power difference persisted with identical inputs and launches. The
individual contributions of temperature, voltage and sensor offsets are unknown.

The earlier four-row graph captures allow comparison at the same position
in the same verification pass. Across the first 14 complete passes of
the bounded score-reuse build, each rank issued 1,197 target kernels
from embedding through the vocabulary tile maxima. The local spans were
56.65 and 56.14 ms. Across the last 13 of those passes the first
all-reduce averaged 483 µs on rank 0 and 16 µs on rank 1. From the end
of the draft confidence kernel to the next verification input upload the
same ranks took 268 and 707 µs. The mean complete head-to-head cycle
was 62.78 and 62.76 ms. The source-selection control capture showed the
same ordering. These intervals include host work and peer coordination.

Two changes can be measured independently. The journal's live TCP
connection used the management LAN. Moving it to the direct Spark link
could recover part of the roughly 0.4 ms start skew per pass. Separately,
publishing scheduler meters scanned 276,480 expert chunk mappings and
15,360 expert descriptors on each rank. Their counts are available from
the pool and its free list. Removing these scans should save roughly
0.1 ms per publication if the CPU streams the metadata from shared
memory. The rank decode-step counter includes collective waits and
ends before that rank publishes its meters, so both the next consumer
and whole-request time matter.

On binary `b81fb0e77794`, six read-free repeats per workload at
concurrency one compared the 2.5 GbE management link with TCP over the
direct 200 GbE link between two management-link control starts. The peer
journal socket used the selected interface on each start. Expert
collectives kept their RoCE configuration. All completions, accepted
drafts and rank operation streams matched, and both server processes
reported zero swap.

| Journal route | Prose decode tok/s | LRU decode tok/s | Intervals decode tok/s | Engine decode seconds for one mean completion of each | Corresponding client wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Management, first start | 45.259 | 59.440 | 65.595 | 8.473 | 9.427 |
| Direct | 45.356 | 59.616 | 65.747 | 8.452 | 9.418 |
| Management, second start | 45.205 | 59.460 | 65.863 | 8.469 | 9.408 |

The direct link saved 19 ms of engine decode against the mean of the
controls, about 0.22%. Whole-request time lay between the controls.
The direct-link rank-local step times still differed by 420–436 µs per
pass across the three workloads. Changing the link explains little of
the observed skew. The 24,292-token tool prompt with zero cached tokens
took 36.606, 36.491 and 36.679 seconds of prefill in run order.

With the management route fixed, the constant-time occupancy calculation
(`e546f513f455`) ran between two starts of its unmodified control
(`fafd7c17a617`). For one mean completion of each task, whole-request
time was 9.295, 9.283 and 9.310 s. Engine decode took 8.348, 8.341 and
8.352 s. Across 141 passes per set of completions, the prediction was
14 ms for one eliminated 0.1 ms scan per pass. Observed savings against
the mean control were 19 ms wall and 8.5 ms inside decode steps.
The LRU task accounted for most of the decode improvement. Cold prefill
took 36.640, 36.437 and 36.320 s, which leaves its effect inconclusive.
All 46 post-request rank snapshots in the candidate matched the first
control's resident chunk count, resident bytes and total chunk count.
Both ranks agreed on the operation stream within each start. The
rank-local decode timers still differed by 433–444 µs per pass on the
candidate. Removing the scans cuts CPU work on both ranks.

A separate CPU trace on the constant-time build used matched function
addresses from its link map. Across 171 consecutive inter-step gaps per
rank during three warm prose requests, rank 0 averaged 8.9 µs from the
previous scheduler step returning to the next step starting. This included
4.0 µs inside the journal send. Rank 1 averaged 450.7 µs across the same
boundaries. It spent 5.6 µs before entering the journal read, 436.4 µs
inside it and 8.7 µs from the read returning to the scheduler step.
Decoding the journal record accounted for 4.5 µs of that final interval.
Expert occupancy telemetry took 1.2 and 1.8 µs on the two ranks. The
durations are rank-local. The reader interval includes any wait for the
leader to produce the record, TCP delivery and waking the peer thread.
The trace did not time those three events individually.

A subsequent two-host TCP and scheduler trace matched 506 packets. Bidirectional
packet timestamps bounded the peer clock offset to a 34 µs interval. Across
111 matched steady decode ticks, the mean interval between the two hosts'
packet capture timestamps was 279–313 µs. On Spark 2, packet capture to
thread wakeup averaged another 18 µs, wakeup to running 100 µs, and running
to entering the receive syscall 5 µs. The packet interval includes the
network interfaces and host networking. These times describe the start of
a pass and can also appear in the first collective's wait.

A same-process crossover tested the peer wakeup hypothesis on production
binary `b81fb0e77794`. Spark 2 advertises a 433 µs exit latency for its
deepest CPU idle state. A process held a 50 µs CPU latency request on
that node only, for one client request at a time. Each task had six
ordinary and six restricted warm requests in interleaved order. Each
pair of arms had identical text, token counts, speculative passes and
acceptance, zero expert bytes and zero process swap.

| C1 workload | Peer idle restriction | Deepest idle entries, all peer CPUs | Rank step difference, µs/pass | Rank 0 engine decode, ms/request | Client wall, s/request |
| --- | --- | ---: | ---: | ---: | ---: |
| Prose | Ordinary | 23,059 | 418.7 | 3,445.2 | 3.8663 |
| Prose | 50 µs | 0 | 395.3 | 3,439.2 | 3.8582 |
| LRU | Ordinary | 22,933 | 443.7 | 3,542.7 | 3.8493 |
| LRU | 50 µs | 0 | 404.3 | 3,537.0 | 3.8544 |

Eliminating deep idle removed 23–39 µs of the rank difference. The
remaining 395–404 µs merits separate timing of when the journal record
becomes available and when the reader runs. Per-request wall time moved
in opposite directions. The latency request expires when its file
descriptor closes.

On base `f5695755`, binary `d328a272256c`, a bounded socket busy poll
on Spark 2 tested whether receiving the next active tick sooner could
recover roughly 0.4 ms per pass. The peer uses a blocking receive with
a 512 µs Linux NAPI polling budget while work is pending. Idle ticks
use the ordinary poll path. Two ordinary starts and two blocking-receive
starts with a zero polling budget bracketed the active-poll start.
Each start used six warm C1 requests per workload. Text, speculative
acceptance, pass counts and expert bytes matched. Neither rank read any
expert data or used swap on the measured warm requests.

For one mean completion each of prose, LRU and intervals, ordinary
polling took 8.328 and 8.322 s of engine decode. Blocking receive alone
took 8.330 and 8.342 s. The 512 µs setting took 8.266 s and reduced
the difference between rank-local step timers from 427–458 µs to
23–24 µs per pass. Across 141 passes that recovered 56–62 ms against
ordinary polling, close to the predicted 56 ms. Client wall time for
the same three completions fell from 9.265 and 9.248 s to 9.191 s.
Cold tool prefill took 36.43 and 36.42 s on the ordinary starts and
36.46 s with bounded polling.

A second 1,536-token review on `e531df37d1f7` used variable width.
Both ranks recorded 535 decode passes, 402,558 expert groups, 42.372 GiB
of expert reads and 53,810 collectives over the request. Expert read-wait
counters differed by 0.42 s, with Spark 1 accumulating more time.
Reconstruction counters differed by 0.35 s in the other direction.
These intervals can overlap. Neither rank consistently took longer at
both stages.

With bounded peer polling enabled on `11b42c673309`, a same-process
crossover pinned Spark 2's scheduler thread to an X925 core in each CPU
cluster. Six rotations per workload preserved the output, acceptance and
zero expert reads. Summing one mean completion each of prose, LRU and
intervals gave 7.4751 s with the normal CPU set, 7.4748 s on CPU 7 and
7.4712 s on CPU 17. The mean rank timing gap stayed between 23 and 24 µs.
The paired sums varied in both directions across rotations. The results
leave the effect of pinning on end-to-end decode inconclusive.

On a warm 1,536-token review with binary `f03bfc9b941e`, both ranks
recorded 535 decode steps, 53,600 collectives and 7.734 GiB of expert
file reads. Rank-local decode time was 33.149 s on Spark 1 and
33.130 s on Spark 2. The difference averaged 36 µs per pass. These
timers include time each rank spent waiting at a collective.

A second focused comparison used the corrected mixed-prefill binary
`5ddcbd3f3cdb` and 32 verification rows. Warm prose took 3.206 s of
engine decode on Spark 1 and 3.204 s on Spark 2. Both processed 45,259
expert groups across the request and both read zero expert bytes. On
the third 1,536-token review, each processed 372,187 groups and read
2.48 GiB. Rank decode times were 30.665 and 30.653 s. The expert
counters cover the request, including its small uncached prompt suffix.

### Choosing verification width for code and copied text

On the tensor-core CSA2 and constant-time cache telemetry build
`e546f513f455`, two control starts selected three or five neural
proposals using recent acceptance. The intervening confidence variant
computed five proposals and used their confidence to verify three,
four or five. A strong history match could extend either policy to
seven proposals. These focused C1 rows use total engine decode tokens
divided by total engine decode time over three read-free repeats per
workload and start.

| Width policy | Prose tok/s | LRU tok/s | Intervals tok/s |
| --- | ---: | ---: | ---: |
| Recent acceptance, first start | 45.92 | 62.45 | 73.91 |
| Recent acceptance, single-pass shared expert | 45.74 | 62.00 | 73.36 |
| Proposal confidence, ordinary shared expert | 47.43 | 67.09 | 73.43 |
| Recent acceptance, last start | 45.83 | 62.40 | 73.77 |

Both code tasks passed their execution checks. Confidence changed the
prose, LRU and review text. Interval output was identical. The
1,536-token review took 522 passes with confidence and 524 on both
controls. On the first repeat it read 10.30 versus 9.62 GiB per rank
and took 34.90 versus 34.80 s wall. The exact 82,756-token edit took
4.50 s wall on its final read-free repeat with confidence and 4.55 and
4.59 s on the controls. These timings include the small uncached prompt
suffix. The shared-expert-only change preserved the baseline review
and pass count.

### Overlapping residual coefficients with the next sublayer

The four-stream residual uses the preceding site's coefficients to form
the normalized input to attention or the FFN. The current site's coefficient
projection can therefore run on the side stream until the residual update
needs its result. The split path retains the final join and CUDA graph
capture. The GPU fixture matched the normalized input and the coefficient
outputs of the single-pass implementation.

On source base `f5695755` with the local serving changes, binary
`ecad2456963da28f040f983a878e5b79de749f4dd5baaf7f9405c582c791b1fd`
ran one split start between two controls. Each start used confidence-based
neural width up to five, a ten-token history tail and four warm C1 repeats
per short task. Output, acceptance and expert-read bytes matched across
starts. The short warm tasks required zero expert reads. Mean decode time
for one completion of each was 7.742 and 7.734 s on the controls and
7.693 s with the split. The three tasks took 120 passes in total, so the
observed saving was about 0.38 ms per pass across the two-rank world.
Cold prefill of the 24,292-token tool prompt took 36.34–36.38 s on the
three starts.

The 1,536-token review produced the same text in 535 passes on every
start. On its third repeat each rank read 7.50 GiB. Decode took 34.148,
33.900 and 34.057 s in run order. On its first repeat each rank read
42.37 GiB and decode took 39.434, 39.429 and 39.321 s. The split helped
the lower-I/O review and all three read-free short tasks. The result on
the highest-I/O review is inconclusive.

Specializing the dot-product kernel alone had a different outcome. At
four rows and 80 distinct sites, the replay predicted 0.034 ms saved per
target pass. On a separate matched comparison with a two-token history
tail and five read-free repeats per task, mean prose decode took 3.357 s
with specialization and 3.343–3.345 s on the controls. The LRU and
interval timings overlapped or were close to the controls. These results
favor the stream split when combining changes.

### Verification expert reuse and the linked GPU kernel

In the four-row top-six replay, varying the route changes the number of
distinct expert shards while leaving the 24 assignments fixed. Across
34 real route records and two reverse-order timings per record, the
five-stage packed b12x reader took 392 µs at ten distinct experts, 695 µs
at eighteen and 924 µs at twenty-four. A linear fit added 38.13 µs per
distinct shard with 1.8 µs RMS residual. Distinct packed payload divided
by elapsed time was 233–237 GB/s across those three groups. This is an
isolated GPU replay with rotating weight storage. Physical DRAM reads and
the cost of individual repeated slots remain unmeasured.

The production executable `b81fb0e77794` and the later serving control
`117c2ea72361` both contained the GPU image from the ordinary packed-scale
export (ARM object SHA-256 begins `264f88aa8582`). The historical
five-stage reader with low weight retention and native FP4 widening came
from a different object (`d7f50b937783`). The objects have the same
host ABI and symbol. Selecting a runtime flag or comparing host symbol
names cannot distinguish their GPU images.

Relinking only the packed expert object on base `f5695755` produced
control `117c2ea72361` and five-stage candidate `7a2055597e14`.
The packed expert fixture passed on both builds. Twenty sampled serving
routes in the four-row replay averaged 719.0 and 710.0 µs, predicting
0.36 ms saved over 40 expert layers. Every replay matched reference output.

Each serving start used the same 24,292-token cold tool prompt, completed
tool exchange, five read-free C1 repeats per short task and a frozen review.
The two controls bracketed the candidate. Engine decode took 7.738 and
7.726 s for one mean completion of each short task on the controls, and
7.625 s with the five-stage reader. That saves 0.89 ms per pass over 120
passes. The four-row replay samples one verification width. Serving uses
variable widths and includes subsequent kernels and TP collectives.
The relative contributions to the additional saving remain unresolved.

| Packed expert reader | Cold tool prefill, s | Prose decode tok/s | LRU decode tok/s | Intervals decode tok/s | Third review decode, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary, first start | 36.43 | 47.56 | 67.78 | 72.75 | 34.199 |
| Five-stage, native FP4 widening | 36.54 | 48.04 | 68.71 | 74.66 | 33.721 |
| Ordinary, second start | 37.46 | 47.54 | 67.84 | 73.24 | 34.165 |

The third review produced the same 1,536 tokens, used 535 passes and read
7.73 GiB per rank on every start. The first review read 42.37 GiB per
rank and took 39.75, 39.14 and 39.35 s of engine decode in run order.
Output, short-task acceptance and expert bytes matched between starts.
Each rank reported zero process swap and the rank operation streams agreed.

### Reusing the draft vocabulary weights for target verification

The ordinary four-row target head reads roughly 496 MB of packed BF12
weights per rank. The MXFP8 head already resident for neural drafting
uses 341 MB including scales. At 235 GB/s of useful weight reads, the
155 MB difference predicts about 0.66 ms saved per pass before selection
and rescoring. The optional compact verification path scores with MXFP8,
keeps candidates within four logits of the local maximum and recomputes
their dots with the original BF16 rows. A grammar mask that excludes the
local winner can still request the original full target logits.

On binary `51ecf64ce220`, shadow mode compared both heads on identical
hidden states from the tool exchange, prose, two code tasks, a review and
an exact edit. All 9,865 global row winners and all 19,730 local winners
agreed across 2,056 passes. The largest absolute difference in the winning
score was 0.000397. Candidate screening and the BF16 reduction order can
change winners on other inputs.

Two full-head starts bracketed the timed screen at C1. For one mean warm
completion of each short task, the two full heads took 7.594 and 7.590 s
of engine decode and the screen took 7.531 s. That recovers 0.51 ms per
pass over 120 passes. Prose, LRU and intervals ran at 48.67, 69.46 and
75.73 tok/s on the screen. The third review took 33.704, 33.331 and
33.624 s of decode in run order, with identical output, acceptance and
7.73 GiB of expert reads per rank. The cold tool prefill took 36.446,
36.470 and 36.443 s. The read-free 82,756-token edit took 3.438, 3.456
and 3.483 s wall and reproduced the fixture each time.

### Using recent acceptance to choose neural width

On `e531df37d1f7`, two confidence-policy starts bracketed a mapped
confidence read and a policy that compares expected tokens per unit of
verification cost. The mapped read preserved text, steps, acceptance
and expert bytes. Across five warm C1 repeats per short task, one mean
completion each of prose, LRU and intervals took 7.706 and 7.707 s of
engine decode on the controls and 7.704 s with mapped confidence.
The difference is inconclusive.

The cost-based policy took 8.498 s for the same three tasks. In particular
the LRU implementation passed its tests but took 3.561 s and 219 tokens,
compared with 2.748–2.758 s and 188 tokens under the confidence policy.
On the third 1,536-token review, the cost-based policy took 32.419 s,
compared with 34.044–34.127 s, while emitting a different review,
executing 571 passes compared with 535 and reading 3.98 GiB per rank
compared with 7.73 GiB. The review improvement includes a different route
history. The read-free edit also took longer, 3.629 s wall against
3.499 and 3.522 s. These comparisons favored keeping confidence-based
width for the combined serving test.

A separate comparison on `67b0b73e0142` doubled the limit from eight
to sixteen captured shapes per graph family. Each eight-shape control
avoided all target fallbacks and recorded six draft fallbacks. The larger
limit captured two extra draft shapes, for seven and fourteen accepted
rows. One mean completion of each read-free short task took 7.696,
7.696 and 7.688 s of decode in run order (eight, sixteen, eight).
The third review took 34.002, 33.961 and 33.948 s with 535 passes and
7.50 GiB of expert reads per rank each time. The read-free 82K edit
finished in 3.519, 3.511 and 3.518 s wall, of which 3.134, 3.151 and
3.160 s were engine decode. These timings leave the decode effect of
the larger limit inconclusive on the measured requests.

### Ending the neural draft chain once its verification width is known

The confidence policy chooses from three to five neural proposals. Once
even perfect confidence on the remaining positions cannot change its
choice, both ranks can skip those chain calls. The first draft forward
still evaluates the shared projection. The saving is in subsequent
Markov scoring, rescoring, host picks and rank communication. A peer
that still needs another row requests it in the existing distributed
pick. Both ranks must agree to stop.

Two full-chain starts bracketed early stopping on binary `f03bfc9b941e`
with mapped confidence on both Sparks. All three starts matched on
generated text, accepted proposals, pass counts and expert bytes.
Each short task had five warm repeats at concurrency one. One mean
completion each of prose, LRU and intervals took 7.480, 7.442 and
7.472 seconds of engine decode in run order. Most of the saving came
from prose, where a completion eliminated 166 collectives. The LRU
and intervals completions eliminated 56 and six respectively.

The 1,536-token review used 535 passes and 52,118 collectives with
early stopping, compared with 53,600 in both controls. The third
review took 32.917 seconds of engine decode compared with 33.108 and
33.149 seconds. The first review took 38.487 seconds compared with
38.315 and 38.338 seconds, with 42.37 GiB of expert reads on each
rank in all three starts. The read-free exact edit saved six collectives
and took 3.459 seconds wall compared with 3.436 and 3.444 seconds.
The observed benefit is concentrated in requests with shorter neural
proposals. The totals do not isolate the duration of a single pick.

### Combined configuration on two Sparks

Two starts of the original MXFP4 deployment (`b81fb0e77794`) alternated
with two starts of the combined binary (`11b42c673309`, local changes on
`f5695755`). The combined configuration uses the five-stage packed reader,
CSA2 source and listed scoring on tensor cores, wide CSA2 verification,
split mHC, a screened target head and a 512 µs peer journal polling budget.
It allows five neural proposals selected by confidence and a lookup tail of
ten. The original allowed three neural proposals and a lookup tail of four.
Both configurations retained the same expert budget.

| Focused C1 workload | Original, two starts | Combined, two starts |
| --- | ---: | ---: |
| Prose, warm engine decode tok/s | 45.27–45.28 | 49.07–49.13 |
| LRU implementation, warm engine decode tok/s | 59.58–59.61 | 70.06–70.09 |
| Interval merge, warm engine decode tok/s | 65.59–65.66 | 75.86–75.98 |
| First 1,536-token review, engine decode s | 42.09–42.21 | 38.55–38.57 |
| Third review, engine decode s | 36.34–36.36 | 32.96–33.01 |
| Warm exact 82K edit, engine decode s | 4.34–4.36 | 3.072–3.075 |
| Uncached 24,292-token tool prompt, prefill s | 36.58–36.99 | 36.31–40.75 |

The short-task rates pool decode tokens over engine step time from five
read-free repeats per start. Both generated programs matched the original
text and passed their checks. The LRU task used 42 verification passes
compared with 52 on the original, and the interval task used 23 compared
with 30. The two configurations generated different prose and reviews.
The combined third review used 535 passes and 7.73 GiB of expert reads per
rank, compared with 579 passes and 7.98 GiB on the original. Its speedup
therefore includes changes in acceptance and routes. Each configuration
reproduced its own outputs, acceptance and read bytes on restart.
Rank operation streams matched and the serving processes used zero swap.

At the service boundary the exact edit took 3.44–3.45 s wall on the
combined configuration and 4.72–4.74 s on the original. Both completed
the directory-listing tool exchange. The short reply after the tool
result took 1.21 s on the combined starts and 1.05–1.06 s on the original.
It emitted 24 tokens compared with 17. The cold-prefill results do not
establish a speedup on that phase.

### Staging the DSpark gate and down projections independently

A two-rank replay used 288 saved five-token, top-three draft routes,
rotating through the 384-expert weight set on each Spark. The asynchronous
variant stages the next 128 input channels while the tensor core consumes
the current tile. It marks weight loads for early L2 eviction and reads
the packed fragments from shared memory in aligned eight-byte pieces.
Every variant reproduced the original BF16 gate activations and FP32 down
outputs bit-for-bit on all 288 routes.

| Gate/up | Down | Rank 0 whole chain, µs | Rank 1 whole chain, µs |
| --- | --- | ---: | ---: |
| Original | Original | 382.53 | 383.46 |
| Original | Asynchronous, early eviction | 370.85 | 371.23 |
| Asynchronous, early eviction | Original | 394.41 | 395.93 |
| Asynchronous, early eviction | Asynchronous, early eviction | 373.77 | 376.43 |
| Original | Asynchronous, ordinary L2 retention | 384.88 | 385.13 |

These are medians over twelve rotated timings per variant on each GPU.
Both down kernels used 40 registers per thread and zero local memory.
The second tile increased shared memory from 7,168 to 12,288 bytes per
block and reduced the occupancy API's block limit from twelve to seven
per SM. For gate/up the block limit fell from six to four. Using the new
staging only on down saved 11.7–12.2 µs per draft expert layer. With three
draft layers, this predicts about 35–37 µs per neural draft forward when
its consumer sees the full saving. The replay measures the projection
chain and excludes shared-expert overlap and rank communication.

The final port on binary `897251b10b60` used the production projection
code in the replay. Both Sparks reproduced the gate and down outputs on
all 288 routes. The chain median fell from 371.69 to 366.15 µs on Spark
1 and from 369.51 to 365.60 µs on Spark 2. That gives a smaller prediction
of 12–17 µs across the three draft layers before reduction and communication.

Four serving starts used the ordinary, staged, staged and ordinary down
projection in that order. Each start ran twelve read-free C1 repeats per
short task. One mean completion each of prose, LRU and intervals took
7.462, 7.463, 7.468 and 7.468 seconds of engine decode. The third review
took 33.197, 33.205, 33.162 and 33.302 seconds. The 82K edit took 3.457,
3.454, 3.440 and 3.439 seconds wall. Generated text, accepted positions,
pass counts and expert bytes matched the ordinary start on every task.
The serving effect is inconclusive at this resolution. The local chain
measurement ends before slot reduction and the draft's TP collective.

### Waking the CPU from the target graph

The ordinary paging loop checks up to 40 mapped layer flags, queries a CUDA
completion event and yields. A second path polls one shared word for misses.
With `DGPP_EXPERT_DEMAND_SIGNAL=2`, the GPU also writes completion to that
word and a GB10 CPU can wait on its exclusive monitor with a 64 µs timeout.
The CUDA event still confirms retirement. A GPU fixture replayed hits and
misses through the same captured graph and checked that each miss woke the
host and every pass published completion.

Two ordinary starts bracketed the single-word polling and bounded-wait
starts on binary `b37d4ab544d1`. The warm C1 short tasks had five repeats
per start. Output, pass counts, acceptance, expert bytes and both rank
operation streams matched. Both processes had zero swap.

| C1 engine decode, s | Ordinary A | One word | Bounded wait | Ordinary B |
| --- | ---: | ---: | ---: | ---: |
| One mean completion each of prose, LRU and intervals, zero expert reads | 7.477 | 7.470 | 7.476 | 7.466 |
| First review, 42.37 GiB per rank | 38.301 | 38.526 | 38.545 | 38.353 |
| Second review, 9.48 GiB per rank | 33.715 | 33.753 | 33.688 | 33.782 |
| Third review, 7.73 GiB per rank | 33.187 | 33.153 | 33.142 | 33.167 |

During a 25-second window of the second review the two ordinary starts
retired 486–489 billion CPU instructions on Spark 1 and 505 billion on
Spark 2, counting the serving process on both ARM PMUs without scaling.
The bounded wait retired 290 and 296 billion respectively, about 40–41%
fewer instructions. Each process still accumulated roughly 71–72 seconds
of task-clock in that window. ARM event waits leave the thread scheduled.
The wait saved 25–45 ms on the third review and added 192–244 ms on the
first. Read-free decode fell within the controls' range. Ordinary polling
remained selected for the throughput comparison.

### Trading vocabulary-head memory for expert residency

A screened MXFP8 target retains the original BF16 vocabulary rows for
rescoring and grammar fallback. On `11b42c673309`, four serving starts
tested keeping its additional packed BF12 copy, releasing that copy,
spending 452.46 MiB of the freed space on 52 more packed expert shards
per rank, and restoring the original configuration. All four produced
the same text, pass counts and accepted token counts on the short tasks
and the three 1,536-token reviews. Every rank reported zero process swap.

| C1 review | Original, first start | BF16 source only | 52 more shards | Original, last start |
| --- | ---: | ---: | ---: | ---: |
| First review, expert GiB read per rank | 42.381 | 42.381 | 41.106 | 42.381 |
| Second review, expert GiB read per rank | 9.193 | 9.193 | 8.534 | 9.193 |
| Third review, expert GiB read per rank | 6.636 | 6.636 | 5.581 | 6.636 |
| Third review, engine decode seconds | 32.789 | 32.784 | 32.624 | 32.788 |

Avoiding 1.055 GiB of reads on the third review predicts about 189 ms
of raw transfer time at an assumed 6 GB/s per SSD. The observed engine
saving was 165 ms. The first review remained within the control range.
On the read-free LRU task, the larger cache ran at 68.89 tok/s against
69.65–69.89 on the controls. Each start had three warm C1 repeats.

### Verification graphs with changing request membership

The eager scheduler can mix a plain decoder step into an arriving reader's
prefill. A newly prefilled decoder can then have one pending token to
append to the draft rings. The mixed path consumes this token and clears
previous proposals before advancing the target. On the previous path a
four-client request could receive HTTP 503 after the target moved two
positions ahead of the draft. A GPU regression covers consecutive mixed
ticks with freshly prefilled and previously drafted slots.

On `5ddcbd3f3cdb`, two eager starts bracketed paged target CUDA graphs
for multiple active requests. Each start used the same 16-graph limit,
five neural proposals and ten history proposals. Both ranks captured
target graphs for 12 rows across two requests, 18 and 28 rows across
three, and 24 rows across four. The controls captured single-request
targets. In all three starts the per-rank operation streams agreed.

| Warm aggregate engine decode, tok/s | Eager A | Multi-request replay | Eager B |
| --- | ---: | ---: | ---: |
| Interval merge, two clients | 103.47 | 110.05 | 103.86 |
| Interval merge, four clients | 115.99 | 150.82 | 120.52 |
| LRU implementation, two clients | 81.35 | 98.78 | 92.61 |
| LRU implementation, four clients | 94.21 | 85.92 | 98.72 |

These focused rates pool the second and third request groups. Interval
outputs matched. At two clients every interval group took 23 steps
with 45 active request rows. At four clients the replay groups took
25 and 23 steps, against 26–27 on the controls. Scheduling, expert
reads and the number of useful rows per pass contributed to the
four-client result. The LRU completions passed their functional checks
but differed in length and implementation. Four simultaneous requests
including a forced directory tool, capped prose and both coding tasks
completed on each start.

### History-copy width and the draft vocabulary screen

Four starts of the same binary, `5ddcbd3f3cdb`, kept five neural
positions, confidence-based early stopping, the screened MXFP8 target
and 52 additional resident expert shards per rank. The first and last
starts allowed 32 target rows. The middle starts allowed 64, first with
the ordinary MXFP8 draft head and then with a two-bit vocabulary screen
that rescores up to 32 source-weight blocks. The wider ring, rollback
through a window wrap, mixed reader/decoder arrival and interior prefix
snapshots passed their GPU tests. All four starts completed a directory
tool exchange, executable coding tasks and concurrent tool and code
requests. Both ranks agreed on their operation streams and had zero
process swap.

| Focused C1 workload | 32 rows A | 64 rows | 64 rows, two-bit draft screen | 32 rows B |
| --- | ---: | ---: | ---: | ---: |
| Warm prose decode, tok/s | 49.58 | 49.47 | 42.27 | 49.55 |
| Warm LRU decode, tok/s | 69.37 | 69.70 | 56.20 | 69.89 |
| Warm interval merge decode, tok/s | 76.33 | 76.20 | 73.80 | 76.24 |
| Third 1,536-token review, engine decode seconds | 30.665 | 32.850 | 35.303 | 30.617 |
| Third review, expert GiB read per rank | 2.479 | 8.648 | 7.436 | 2.479 |
| Warm 82,756-token exact edit, engine decode seconds | 2.518 | 2.432 | 2.480 | 2.516 |
| Same edit, service wall seconds | 2.860 | 2.802 | 2.842 | 2.884 |

The exact edit returned the same 376 tokens on all four starts. Moving
from 32 to 64 rows reduced it from 16 passes to 11. All three short
workloads retained their text and pass counts with the ordinary draft
head at either width. The two review widths generated different text.
The difference in review latency includes the resulting expert traffic.

On prose the two-bit draft screen reduced time per pass from 58.44 to
57.87 ms, but accepted predictions fell from 1.95 to 1.46 per pass.
On LRU the corresponding figures were 63.88 to 60.19 ms and 3.50 to
2.47 predictions per pass. The interval implementation was identical
and needed an additional pass. The restricted draft vocabulary lost
more time through acceptance than it saved in projection.

`DGPP_DSV41_CONFIRMED_COPY=1` starts an unconfirmed history offer at
up to 31 predictions. Once the target accepts at least 16 predictions
in a pass, that slot may use the configured wider history block on its
next pass. A short acceptance or a mixed plain step resets the slot's
credit. Neural depth and verification arithmetic stay the same. This
limits work after an early rejection while retaining wider offers in
sustained copies.

On the same 64-row binary and allocation (`49cdb4cde274`), an
unconditional 64-row offer and a confirmed offer both completed the
warm edit in 11 passes with 364 accepted predictions. Confirmation
reduced engine decode from 2.437 to 2.191 s and wall time from 2.79
to 2.57 s. It reached the 63rd prediction on three passes compared
with five. The request processed 30,864 expert groups per rank compared
with 32,839, with zero expert file reads in both cases. At the measured
four-row reader bandwidth, 1,975 fewer 8.70 MiB shards would save
about 77 ms if each shard were read once. The total saving was 246 ms.
Verification also changes attention and dense projection row counts.
The group counter alone cannot apportion the remaining time.

With confirmation, the third review reproduced the 32-row review
text and its 516 passes and 2.48 GiB per-rank reads. It took 30.601 s
of decode. Unconditional width 64 produced a different review in
32.830 s. The two 32-row starts took 30.617 and 30.665 s and used
16 passes for the edit.

### Scoring the allowed vocabulary on grammar fallback

The two ranks own disjoint vocabulary slices. A legal unmasked local
winner needs no additional work. When a mask rejects that winner, the
previous screened target could recompute all 64,640 local BF16 weight
rows for the verified batch. A 5,120-element row makes that about
662 MB per rank, or 2.8 ms per full read at an assumed 235 GB/s.
Different masks can share a full-head restoration within one pass.

With `DGPP_DSV41_SPARSE_GRAMMAR=2`, a globally small mask can select
up to 32 local logits from the original BF16 weights. Only the
64-vocabulary-row tiles containing an allowed ID run through the
existing unsplit tensor-core projection. A rank with no allowed IDs
returns an empty local candidate. The full calculation remains available
for a dense mask or a different head reduction. The GPU fixture compared
selected FP32 logits bitwise against the full output at 4, 19 and 37
hidden rows, including disjoint tiles and the final partial tile.

On binary `49cdb4cde274`, two ordinary starts bracketed the restricted
projection. Each tool had five warm, read-free C1 repeats after priming.
The tokens, arguments, accepted proposals and passes matched. The
directory call returned 44 tokens. The strict enumeration returned a
164-token call with the requested path.

| Warm tool request | Ordinary A | Restricted projection | Ordinary B |
| --- | ---: | ---: | ---: |
| Directory, engine decode ms | 435.78 | 418.84 | 434.94 |
| Directory, service wall s | 0.860 | 0.857 | 0.860 |
| Strict path, engine decode ms | 2,200.00 | 2,163.44 | 2,194.70 |
| Strict path, service wall s | 2.478 | 2.450 | 2.480 |

Across the first control's entire workload, Spark 1 restored its full
head 79 times and Spark 2 did so 111 times. The restricted projection
start recorded zero full restorations on both ranks. Spark 1 evaluated
151 restricted rows and Spark 2 evaluated 38. One full restoration can serve several restricted rows. A common
routing schedule can therefore give the ranks different amounts of
vocabulary work. Per-call wall time includes the uncached prompt suffix,
service scheduling and delivery in addition to engine decode.

### Spending the smaller attention workspace on 128 more expert shards

With confirmed history growth and restricted grammar projection enabled
on `49cdb4cde274`, increasing the expert budget from 109,595,727,872
to 110,763,579,392 bytes added 128 whole expert shards per rank. Each
start ran the same tool and concurrent coding workloads before three
1,536-token reviews. Request arrival order in concurrent groups can
vary. The review output, pass counts and acceptance matched.

| Review | Expert GiB per rank, original → larger pool | Engine decode s, original → larger pool |
| --- | ---: | ---: |
| First | 38.021 → 35.543 | 36.135 → 35.582 |
| Second | 6.627 → 5.792 | 31.949 → 31.586 |
| Third | 1.652 → 0.905 | 30.548 → 30.342 |

The third review avoided 0.747 GiB per SSD, equivalent to about 134 ms
of raw transfer time at 6 GB/s. The engine saved 206 ms. Storage waiting,
admission and reconstruction can overlap execution on each rank.
One mean completion each of the three warm read-free short tasks took
within 0.04% of the original time. Both ranks processed 372,187 expert
groups across the third request. Decode took 30.342 s on Spark 1 and
30.330 s on Spark 2. Afterwards the operating systems reported 1.95
and 2.11 GiB available, and neither serving process had swapped.

### Compact winners across multiple requests

Capturing a multi-request target graph and returning compact vocabulary
winners are independent choices. With compact batched winners, the first
trial used the MXFP8 screened head for multiple requests as well as C1.
On four simultaneous LRU requests, two matched 58-step groups produced
751 decode tokens each. Mean time per step fell from 120.28 and 120.07 ms
with full host mirrors to 117.84 and 118.16 ms. At two clients the
implementations and pass counts changed, and aggregate LRU throughput
fell from 97.61 to 77.78 tok/s. Returning compact neural draft winners
as well gave mixed results across the two coding tasks and concurrencies.

A separate variant, `DGPP_DSV41_GPU_CANDIDATES=3`, keeps the canonical
BF16 multi-request head and transfers rank-local winners. C1 keeps its
screened target. A GPU fixture checked slot offsets, winners, full-logit
fallback and rollback. With the 103.16 GiB expert budget, the full and
compact returns took 23 steps and produced the same 238 total decode
tokens on both warm two-client interval groups. Their aggregate rates
were 108.84 and 108.78 tok/s respectively. On four clients they were
148.92 and 131.44 tok/s, with 3.82 and 3.65 active requests per step.
The differing batch membership contributed to the four-client result.
The selected service retains multi-request target graphs and full
batched outputs.

### Paired GPU timelines on the selected MXFP4 binary

A warm 48-token coding request ran through 15 verification passes using
four to six target rows per pass on binary `49cdb4cde274`. Both ranks
reported zero expert file bytes and zero process swap. The diagnostic
reserved 2 GiB per rank from the expert budget for Nsight. The preceding
uninstrumented serving comparisons used the full budget.

| Per target pass, mean | Spark 1 | Spark 2 |
| --- | ---: | ---: |
| Kernel launches in the measured target span | 1,200 | 1,200 |
| Target span, ms | 56.652 | 56.599 |
| Routed expert kernel duration, including overlap, ms | 30.102 | 30.280 |
| Routed expert kernels running alone, ms | 24.660 | 24.544 |
| Dense projection kernels running alone, ms | 11.073 | 11.055 |
| Multiple categories active, ms | 16.048 | 16.119 |
| No recorded GPU kernel or copy active, ms | 0.296 | 0.347 |

Each span begins at the target's token hash and ends at its vocabulary
rescoring kernel. The mean interval to the next token hash over the 14
complete cycles was 62.861 and 62.865 ms. Of 600 matched routed expert
calls, 249 ran longer on Spark 1. The mean duration difference was
4.45 µs in Spark 1's favor. A busy kernel can wait internally for memory
or communication. The trace measures concurrency and elapsed device time.
Physical LPDDR traffic and the cause of the boards' power difference
remain open.

The 11 four-row target passes averaged 54.00 ms on Spark 1 and
53.95 ms on Spark 2. The three six-row passes averaged 65.38 and
65.30 ms. Routed expert kernel time grew from 28.03 to 37.01 ms on
Spark 1 and from 28.21 to 37.31 ms on Spark 2. These are different
token positions and routes within one captured request. They identify
the stage that grew with width in this sample.

### Scheduling the shared expert alongside target routing

In each paged target layer, the shared expert and the top-six router read the
same normalized input. The routed projection consumes the prepared route
packet. Both expert branches write disjoint slots. The GPU joins them at
the weighted sum before the TP reduction.

The proposed saving was 3–4 ms per target pass if a 24-block shared grid,
routing first and four-row reuse could move exposed shared work under b12x.
On binary `49cdb4cde274` (working tree based on `f5695755`), both GPU
traces covered the same 48-token coding continuation, 15 passes, 33
accepted proposals and zero expert file reads. The shared projection
finished first on **all 600 target-layer calls per rank** in the baseline.
Here are mean times on Spark 1. Spark 2 showed the same handoff.

| Target-layer interval | Original schedule | 24 shared blocks, router first, four-row reuse |
| --- | ---: | ---: |
| Router kernel | 49.0 µs | 20.5 µs |
| Router end to b12x start | 18.6 µs | 50.5 µs |
| First branch start to b12x start | 69.7 µs | 71.0 µs |
| First branch start through slot combination | 825.1 µs | 835.7 µs |
| Complete target pass, including all 40 layers | 56.65 ms | 56.88 ms |

Four-row routing changed from a 48 × 4 grid to 48 × 1. On those passes
the packet kernel finished 12.5 µs before b12x started in the control
and 59.3 µs before it started with the combined settings. The timestamps
locate the delay between GPU operations. The limiting resource at that
point remains unidentified.

In ordinary serving, each process start ran four warm C1 repeats of
three tool-enabled tasks. Outputs, pass counts and acceptance matched
and each measured repeat read zero expert bytes on both ranks. The
opening and closing controls ran at 49.82 and 49.49 engine decode tok/s
on prose, 70.68 and 70.36 on LRU, and 76.66 and 76.02 on interval merge.
The combined settings gave 49.28, 70.22 and 76.54 tok/s respectively.

A separate launch-order comparison kept the original grids, router
arithmetic, expert budget and binary. It generated the same 1,536-token
review in 516 passes. Each fresh start used the same preceding traffic.
The bytes below cover all expert reads during the request on **each** rank.
Decode time comes from engine steps and excludes prefill.

| Review repetition | Expert GiB per rank | Original A, s | Router first, s | Original B, s |
| --- | ---: | ---: | ---: | ---: |
| First | 29.804 | 37.295 | 37.501 | 37.229 |
| Second | 0.396 | 30.234 | 30.484 | 30.185 |
| Third | 0 | 30.212 | 30.377 | 30.237 |

The first run included a fresh 29,587-token prefill. A miss can start its
SSD read earlier when IDs arrive earlier. The full request showed no
latency saving from changing launch order alone. First-read submission
timestamps and router L2 hit rates were not collected in these runs.

### Six-row b12x and dense projection comparisons

The 48-token tool-enabled coding probe used four read-free C1 repeats
after priming on each start. Both ranks reported zero swap and matching
operation streams. The dense comparison used `49cdb4cde274`.
The predicted saving from scale-load reuse or weight lookahead was
0.3–0.8 ms per pass. Median engine decode time with warp scale loads
was 916.95 ms over 15 passes, compared with 919.80 and 918.05 ms on
the controls, a saving of 0.07–0.19 ms per pass. Lookahead alone took
920.25 ms and combining both switches took 918.75 ms. On the larger
workload, warp scale loads took 37.261 s for the first review and
30.231 s for its read-free repeat, both inside the two controls' ranges.

Binary `ea8e8f82e315` (working tree based on `f5695755`) allowed
40 persistent b12x blocks for exactly six rows. Both ranks' traces
confirmed that four- and five-row calls still launched 32 blocks and
six-row calls launched 40. The predicted saving was 0.3–0.6 ms per
pass averaged across the request. Median time was 924.45 ms against
917.90 and 917.15 ms on the same executable with 32 blocks. Each
request returned the same 48 tokens in 15 passes. The accepted proposal
counter rose from 33 to 34 and the distribution of row widths changed.

On the ordinary binary, residual-corrected native FP8 `wo_b` shortened
the mean cycle on the 48-token prompt from 61.2 to 57.1 ms. It changed
the text and required 23 passes, compared with 15. C1 engine decode fell
from 51.2 to 35.8 tok/s. The 1,536-token review took 531 passes against
516 and its read-free decode took 31.024 s against 30.212–30.237 s.
The directory tool exchange, two coding checks and exact edit at 82,756
tokens all passed with native FP8.

### Why router-first lost time on the paged target

A second pair of Nsight captures changed only the dependency between routing
and the shared expert. Both starts used 48 shared blocks, the ordinary
one-row router grid dimension and the 32-block b12x kernel. The first
request was a warm read-free code continuation with 15 verification
passes. The second was a different coding continuation with 10 passes
and expert misses. Both launch orders returned matching responses,
acceptance and expert bytes on their respective requests. The two ranks
agreed on each operation stream and had zero process swap. To fit the
profiler, both starts used 4 GiB less expert cache per rank than normal
serving. An earlier profiler run exhausted its temporary SSD space; the
completed captures kept the profiler and its control session in tmpfs.

Here, input ready is the end of the FFN's normalization kernel and IDs
ready is the end of the router kernel. Each cell below is the mean over
the same 600 target-layer calls per rank during the read-free request.

| Time per layer | Spark 1 overlap → router first | Spark 2 overlap → router first |
| --- | ---: | ---: |
| Input ready to IDs ready | 52.3 → 23.7 µs | 51.6 → 24.3 µs |
| End of route packet to b12x start | 14.0 → 46.4 µs | 13.6 → 46.4 µs |
| Input ready to b12x start | 70.9 → 77.3 µs | 70.2 → 77.9 µs |
| B12x kernel duration | 754.2 → 768.7 µs | 752.8 → 754.6 µs |
| Input ready through weighted sum | 828.0 → 848.6 µs | 825.9 → 835.4 µs |

On Spark 1 the shared gate/up kernel occupied 46.1 µs of the 46.4 µs
mean interval from route-packet completion to the b12x start with router
priority. On Spark 2 it occupied 46.2 µs. At four rows, b12x started
within 2.5 µs of gate/up finishing on 411 of 440 layer calls on Spark 1
and 421 of 440 on Spark 2. The final sum already had the shared result ready.

On the request with misses, both ranks and schedules encountered an expert
read during the GPU route-packet interval on the same 169 of 400 target-layer
calls. The only eight threads on each rank issuing both reads and diagnostic
writes accounted for exactly the per-rank expert file-read counter increase
across the capture. Comparing timestamps on each profiler's own clock, the
median time from input ready to the first expert-worker `pread` entry
went from 207.4 to 246.8 µs on Spark 1 and 214.7 to 230.2 µs on Spark 2.
The GPU entered the route-packet kernel earlier. The later interval includes
mailbox publication, host observation, submission and worker dispatch.
These captures identify the endpoints of that interval. Separate publication
and queue timestamps would distinguish the causes inside it. Instrumented
miss times should not be used as ordinary service latency.

#### What holds up the routed kernel after the packet finishes

The CUDA driver reports that the captured b12x node is cooperative. Its
32 blocks require 67 KiB of shared memory each. Two routed blocks cannot
fit on one 100 KiB GB10 SM, so the cooperative grid needs 32 eligible SMs.
The four-row shared gate/up block stages four 5,120-element BF16 rows
and requires 40 KiB. A resident gate/up block therefore prevents a routed
block from using that SM. The small packet kernel can finish while the
routed grid is still waiting for enough SMs. The recorded event joining
the shared branch occurs after b12x, immediately before the weighted sum.

A single-Spark replay used the DGPP gate/up, down, route-packet and
routed kernels with synthetic resident data. The packed b12x GPU image
matched the one in serving binary `49cdb4cde274` byte for byte. With four
rows and prefetch disabled, changing the shared grid from 16 to 17 blocks
crossed the admission boundary. The median packet-end to routed-start
interval over 12 graph replays went from **0.096 to 56.56 µs**.
At 16 shared blocks, 32 SMs were available. At 17, only 31 were available
until a shared block retired. This comparison isolates launch admission;
the durations in the replay depend on its synthetic inputs.

Five- and six-row calls stage three rows per run. Their 30 KiB gate/up
blocks can share an SM with a 67 KiB routed block. With router-first in
serving, b12x started before gate/up ended on all 160 wider calls on both
ranks. On the six-row replay with 48 shared blocks, enabling the 16-block
L2 prefetch raised the median packet-to-b12x interval from **0.13 to
35.86 µs**; b12x started within 0.6 µs of prefetch completion at the
median. With 24 shared blocks the interval was about 0.1 µs with either
prefetch setting. Increasing only the six-row gate/up shared-memory
reservation from 30 to 40 KiB with 48 blocks and prefetch disabled raised
the interval from 0.13 to 42.38 µs, with identical kernel instructions.

#### Router-first serving retest with 16 shared blocks

In the paged target graph, `DGPP_EXPERT_SHARED_BLOCKS=16` caps **both**
the shared gate/up and down grids. The target router still launched
48 × 4, 48 × 5 or 48 × 6 blocks, depending on verification width.
The shared and routed experts overlapped and the shared branch finished
first on all 600 read-free layer calls per rank with router-first.

The remaining four-row wait involved the current layer's FFN prefetch.
Its 16 GPU blocks read up to 20 MiB of resident memory per rank, starting
with the mHC coefficient matrix and FFN norm (about 0.95 MiB), the BF16 router
and bias (about 3.75 MiB), the shared expert's FP8 gate and up projections
(5.625 MiB each) with scales, and about 4 MiB of its down projection.
Nsight records one batched kernel interval for these spans. Its timestamps
cannot identify the individual span in flight at packet completion.

With ordinary prefetch timing and router-first, the median packet-end to
b12x-start gap was 60.9 and 58.8 µs on four rows and about 0.6 µs on
five and six rows. Four-row b12x started within 2.5 µs of prefetch
completion on 422 and 420 of 440 calls. With 40 layers, eliminating the
entire gap could save about 2.4 ms per four-row pass, or 1.75 ms per
pass across this probe's observed widths if other work took no longer.

Moving the same prefetch from after attention's output projection
(`wo_b`) to before it tested that prediction. Both starts used the
same router-first schedule, the shared grid cap, the production
executable `49cdb4cde274` based on working tree `f5695755`, and the
same 15-pass coding continuation. Each profiler start used 4 GiB less
expert cache per rank to accommodate the capture. The table gives
four-row means except for the last row, which covers all 15 passes.

| Interval | Spark 1, ordinary → early | Spark 2, ordinary → early |
|---|---:|---:|
| Packet end to routed start | 59.9 → 35.9 µs | 58.6 → 33.5 µs |
| Attention output projection through its split reduction | 107.0 → 122.4 µs | 106.3 → 122.3 µs |
| End of `wo_a` to routed start | 241.4 → 236.4 µs | 242.7 → 233.1 µs |
| End of `wo_a` through expert combination | 953.5 → 950.6 µs | 937.7 → 946.4 µs |
| Mean complete target pass | 57.43 → 57.40 ms | 57.35 → 57.39 ms |

With the earlier window, b12x started within 2.5 µs of the packet on
216 and 229 of 440 four-row calls, compared with 7 and 3. On 436 and
435 calls it began while the prefetch kernel was still executing. The
GPU can admit the routed grid before the entire prefetch finishes.

The uninstrumented full-budget retest used the same binary and traffic on
five starts. Launching the router before the capped shared expert gave
30.446 and 30.480 s of engine decode on the read-free 1,536-token review.
The opening and closing controls, with the same cap and the original
overlap, took 30.327 and 30.331 s. On the first review with 22.245 GiB
of reads per rank, router-first took 37.108 and 37.283 s against 37.084
and 37.190 s. Moving the full FFN prefetch before `wo_b` under router-first
took 30.833 s read-free and 37.536 s with those reads. All five starts
produced identical text in 516 passes with 1,020 accepted proposals.
The warm latency cost of moving the full window earlier survived the
profiler-free comparison.

A separate four-row graph replay held the router, shared 16-block grids,
cooperative 32-block b12x grid and synthetic resident weights fixed.
The median packet-end to routed-start gap was 0.10–0.13 µs with the
FFN prefetch disabled and 40.21–41.94 µs when enabled. Five- and six-row
gaps remained 0.10–0.13 µs. A preferred carveout of 100% on the prefetch
kernel still executed with a 16 KiB carveout on four rows and gave a
44.42 µs gap. The hint did not isolate the effect of changing the
four-row carveout. The prefetch by itself requests zero dynamic shared
memory. Adding its block count to the shared expert's block count
cannot determine how many SMs admit a cooperative grid.

#### Dedicated layer-router prefetch and the first target layer

The dedicated window reads about 3.75 MiB per rank. The FFN mHC and
normalization weights keep their original release after `wo_b`. The
shared expert fetches its weights when its kernels run. In the preceding
four-row capture the median time from the end of `wo_a` to router launch
was 145 and 149 µs, including 24 and 30 µs inside the attention all-reduce.
Serving the router within 145 µs would require about 27 GB/s per rank
provided the prefetch kernel could start immediately.

With the router-only window released before `wo_b`, it finished ahead
of routing on 548/600 and 556/600 warm target layer calls. The median
headroom was 22.5 and 24.5 µs. All 15 layer-zero calls missed the
deadline on each rank. The initial attention-prefetch kernel ahead of
the router batch on the side stream actually started a median 22 and
21 µs *after* layer-zero routing began. The router prefetch followed the
end of that kernel by a median 10 and 14 µs. CUDA graph node creation
order identifies these batches even when execution is delayed.

The warm four-row median packet-to-routed gap fell to 0.51 µs on both
ranks. Shared down completed before routed execution on all 600 warm
layer calls per rank. Compared with the preceding ordinary router-first
profile, four-row mean shared gate/up time grew from 99–100 to 274–275 µs.
Routed execution started 62–64 µs sooner after input readiness and lasted
72–92 µs longer. Those profiles used different executables and cannot
attribute the longer runtime to a particular memory counter. A control
and candidate on the same executable `ca25fd69aec9` confirmed the
end-to-end cost. The 1,536-token decode rose from 30.543 to 30.977 s
read-free and from 37.391 to 37.697 s on the first review with expert
reads. Responses, acceptance, expert bytes and operation streams matched.

Across 14 transitions in the warm DSpark capture, a median 6.24–6.26 ms
and 171 GPU kernel launches separated target passes. The end of the
final proposal collective was much closer to the next use of the layer-zero
router, a median 616 µs on Spark 1 and 674 µs on Spark 2. Prefetching
there would require keeping the lines useful through the first attention
layer. The intervals measure when the fetch could run. Cache residency at use would require separate counters.

Moving layer zero's router to the first prefetch at graph entry and
releasing later routers before `wo_a` closed the deadline gap. On binary
`bf7e152393fa`, the prefetch completed before routing on all 600 warm
layer calls and all 400 calls on the miss-bearing request, on both Sparks.
The latter included 169 layers with expert reads on each rank. Across
both requests the smallest lead was 26.8 µs on Spark 1 and 26.0 µs on
Spark 2. Layer zero itself had at least 465 µs to spare and finished its
weight fetch before routing on all 25 passes per rank. The profiler
records completed loads. It cannot tell which lines survived in L2
until the router read them. Median layer-zero router kernel durations
on the warm request were 26.0 and 24.9 µs. Prefetching at the end of the
preceding draft cycle was not exercised in these comparisons.

#### Shared-weight warmth versus overlap with the routed grid

Changing the router schedule and removing shared prefetch in one arm
cannot isolate either effect. A four-row replay on one Spark varied the
cache treatment and the routed start independently, using the actual
shared and b12x kernels with synthetic weights and identical routes.
Every replay first streamed a 64 MiB buffer, then read the same number
of bytes as the three shared projections. The warm treatment read the
shared FP8 weights and the control read unrelated data. Those reads
completed before the timed section in both arms. The router and the
16-block shared grids used the same launch order and arithmetic. A
one-block timer supplied a 60 µs delay for the delayed routed arm.
The serial arm waited until the shared down projection completed.
Each cell is the median of 24 graph replays, in microseconds.

| Shared weights | Routed start | Shared gate/up | Routed kernel | Router start until both branches finished |
|---|---|---:|---:|---:|
| Control | Immediate | 238.2 | 311.4 | 358.3 |
| Warm | Immediate | 191.6 | 286.6 | 320.8 |
| Control | Delayed by 60 µs | 139.4 | 287.1 | 375.0 |
| Warm | Delayed by 60 µs | 102.3 | 268.6 | 355.4 |
| Control | After shared down | 90.1 | 252.3 | 425.6 |
| Warm | After shared down | 78.2 | 251.2 | 407.3 |

With equal routed admission, warming the shared weights reduced the
immediate path by 37.5 µs. Holding warmth constant and delaying b12x made
gate/up much shorter but lengthened the combined path by 34.7 µs.
Concurrency and cache state each affect elapsed kernel duration. The
replay excludes the cost of bringing the weights into cache and uses
a synthetic expert working set. Serving measures whether the gain pays
for that preparation. In the earlier combined serving window, the
prefetch overlapped other GPU kernels for all but a median 1.9 µs of its
126–130 µs four-row interval on each rank. Kernel overlap does not
measure the available memory bandwidth.

In ordinary TP2 serving on binary `01b15da96f12` (working tree based
on `f5695755`), every dedicated-router arm put layer zero's router at
graph entry and warmed subsequent routers before `wo_a`. Only the number
of shared FP8 projections in the post-`wo_b` FFN normalization window
changed. Router-first execution and the 16-block shared cap applied to
every arm, including the combined-window reference. The projections
contain 5.625 MiB of FP8 payload each per rank, plus scales.

| Prefetch schedule | First review, 22.245 GiB read per rank | Second review, 0.211 GiB | Third review, zero expert reads |
|---|---:|---:|---:|
| Ordinary combined router and shared window | 37.357 s | 30.539 s | 30.465 s |
| Dedicated router, no shared projections | 37.412 s | 30.889 s | 30.904 s |
| Dedicated router, shared gate | 37.312 s | 30.631 s | 30.658 s |
| Dedicated router, shared gate and up | 37.209 s | 30.579 s | 30.523 s |
| Dedicated router, shared gate, up and down | 37.363 s | 30.613 s | 30.570 s |

Times cover engine decode of the same 1,536-token completion. Each
arm took 516 passes with 1,020 accepted proposals, returned identical
text and issued the same expert bytes on both ranks. Rank operation
streams matched and all serving processes had zero swap. These are
focused C1 comparisons, with one long review per cache condition on
each fresh start. They support a 0.380 s warm saving from restoring gate
and up at fixed router scheduling. The 0.059 s warm difference between
that configuration and the ordinary window, and the opposite 0.148 s
difference on the miss-bearing review, do not establish an overall
throughput advantage for either schedule.

Paired traces on the same executable compared zero shared projections with
gate/up prefetch. The router window completed before routing on all 600
warm layer calls per rank in both settings. Adding gate/up made the
later FFN prefetch last a mean 95–99 µs at four rows, compared with 10 µs
for mHC/norm alone. It was still active at packet completion on 91–93%
of four-row calls. The router itself took about 9 µs longer even though
its dedicated prefetch had finished. The trace cannot distinguish cache
eviction from competition for memory or execution resources.

| Four-row mean | Spark 1, no shared → gate/up | Spark 2, no shared → gate/up |
|---|---:|---:|
| Router duration | 16.7 → 25.7 µs | 16.7 → 25.4 µs |
| Packet end to routed start | 0.54 → 21.1 µs | 0.53 → 17.3 µs |
| Shared gate/up duration | 275.5 → 93.1 µs | 277.7 → 96.8 µs |
| Shared gate/up time overlapping the routed kernel | 270.8 → 66.5 µs | 273.2 → 74.3 µs |
| Routed kernel duration | 782.7 → 727.3 µs | 781.0 → 713.6 µs |
| End of `wo_a` through the expert sum | 965.6 → 948.1 µs | 966.9 → 936.5 µs |

Across all verification widths the mean target pass fell from 58.72 to
57.66 ms on Spark 1 and from 58.65 to 57.56 ms on Spark 2. On the 169
matched miss layers, the median paired time from FFN input readiness to
first worker read increased by 23 and 4 µs. Earlier SSD submission does
not account for the measured warm improvement. The selected production
schedule uses dedicated router prefetch at graph entry/before `wo_a`,
shared gate/up prefetch after `wo_b`, router-first execution and a
16-block cap on both shared grids. Prefetching just the shared gate/up
earlier than `wo_b` was not tested.

#### One router-first 15.993 MiB window after the attention output projection

On the TP2 MXFP4 target verifier, `DGPP_DSV41_FFN_LOOKAHEAD=5` and
`DGPP_DSV41_SHARED_PREFETCH_PROJECTIONS=2` issue one post-`wo_b` batch.
Every warp traverses the router matrix and bias first (3.751 MiB per
rank), then the mHC and normalization weights (0.947 MiB), then shared
gate and up with their scales (11.294 MiB). The eight spans occupy a
single 16-block ranges kernel. Warps advance independently through the
list. There is no grid barrier after the router, or host wait before
routing. All target layers use the same release point, including layer 0.

The split schedule fetched the same bytes but overlapped the router
read with both attention output projections. Removing that overlap
predicted roughly 16 µs earlier normalized input per four-row layer on
Spark 1, based on the preceding projection durations. A later router
fetch or delayed routed-kernel admission could consume the saving.

All three schedules used binary `94ff8d518686`, built from the working
tree based on `f5695755`. On the full-budget tool-enabled 1,536-token
review every run returned identical text in 516 passes with 1,020 accepted
proposals. The two 15.993 MiB schedules ran on two fresh starts each,
in opposite order around the 20 MiB reference. The split and one-batch
schedules averaged 30.433 and 30.419 s of read-free engine decode,
and 37.289 and 37.393 s with 22.245 GiB read per rank. The single 20 MiB
reference start gave 30.505 and 37.321 s. Cold prefill of the separate
24,474-token prompt averaged 35.31, 35.17 and 35.28 s for split, one
batch and the reference. Each cold request had zero cached tokens.

On matched four-row verification in the two-rank traces, the single
batch took 106 and 110 µs on average in layers 1–39, versus 219 and
212 µs summed across the two split prefetch kernels. Across all 440
warm four-row layer visits per rank, placing the router first in the
single batch produced IDs 29 and 9 µs earlier from the start of `wo_a`.
The packet-end to routed-start gap grew from 16 to 40 µs on Spark 1
and from 23 to 34 µs on Spark 2. Routed execution started 4 µs sooner
and 3 µs later respectively. On 169 matched miss layers the median paired
time from `wo_a` start to the first worker read fell by 18 and 1 µs.
The mean complete target pass fell by 0.20 and 0.31 ms in the warm
short trace. The long uninstrumented results crossed on read-free decode,
and the split schedule was quicker on both miss-bearing repeats.

The router began before the single batch completed on most calls. In
layers 1–39 it began during that kernel on 426/429 four-row visits on
each rank. At layer zero it finished before the FFN prefetch even began
on all 11 four-row passes on both ranks. For the same layers 1–39,
the *routed experts* began within 2.5 µs of prefetch completion on
419/429 and 420/429 calls. The graph orders routing behind its normalized
input and joins the prefetch stream at a later boundary.

#### Router bytes available at first use

A diagnostic build (`e35eb22117c7`) sampled device timestamps from inside
the eight-span single prefetch and from the first target router CTA to
reach its dot-product code. Each of 128 prefetch warps marked one of
32 checkpoints per layer visit. Four warps sampled each checkpoint,
rotating the assignments across visits. A checkpoint depended on the data
returned by the loads to that point. The sampled run took 923 ms of
engine decode and preserved the 48-token output, acceptance, pass count
and zero expert reads of the ordinary run. Only the diagnostic binary
contained the measurement code.

In four-row layers 1–39, the median router start was 35/39 µs after the
first sampled prefetch warp started on Spark 1/2. Prefetch warps were
still executing for another 68/65 µs at the median. The fraction of
sampled warps past a particular offset at router start is distinct from
the fraction of matrix bytes completed. At the end of the 3.75 MiB router
matrix, those warp fractions were 81% and 92%. At the end of the shared
gate they were 1.6% and 2.7%. Weighting the sampled completion fractions
by the 256 KiB router intervals put mean completed matrix bytes at
about 3.66–3.71 MiB on Spark 1 and 3.71–3.73 MiB on Spark 2, allowing
for the partially completed interval. These are sampling estimates.
Outstanding reads may already have issued. Completion does not establish
that every cache line survived until its consumer.

For the selective policy, the first five four-row passes calibrated the
largest contiguous prefix whose endpoint and all earlier endpoints had
completed on all four sampled warps on at least 99% of visits on both
ranks. The resulting prefix was 2.5 MiB. Its endpoint met that condition
on 233/234 and 234/234 visits in the six held-out passes. On these
target layers, mode 6 reads exactly that prefix and leaves the remaining
router weights, bias and normalization operands to ordinary demand loads.
Layer zero retains its complete router prefetch at graph entry. Mode 6
can append shared FP8 projections after the prefix. The A treatment
selected none and the B treatment selected gate and up.

#### Selective router and shared-expert prefetch in serving

The smaller window advances the start of shared-weight prefetch by
skipping 1.25 MiB of router matrix per rank in layers 1–39. At the
GB10 peak of 273 GB/s, those bytes represent 4.8 µs of transfer from
DRAM if every line misses L2. The router still consumes all 384 rows.
Any exposed saving depends on where those remaining loads fall, and
whether fetching gate/up sooner helps the routed experts finish sooner.

In A, the entire 2.5 MiB prefetch finished before router launch on
428/429 and 426/429 four-row layer visits on Sparks 1 and 2. Its median
lead was 21 and 8 µs. In B, each warp traversed the same prefix and then
shared gate/up and their scales (11.294 MiB per rank). The combined
kernel remained active for a median 56 and 61 µs after router launch.
These measurements identify when the kernel finished. The individual
warp samples above estimate progress within the window.

The following focused C1 tests used binary `2f56eb630335`, built from
the working tree based on `f5695755`. The decode columns cover the
1,535 tokens after prefill in a 1,536-token tool-enabled review. The
cold prefill column uses a separate 24,474-token prompt with zero cached
tokens. Each start used the same requests in the same order.

| Schedule | Fresh starts | C1 decode, zero expert reads (tok/s) | C1 decode, 22.245 GiB read per rank (tok/s) | Cold prefill (s) |
|---|---:|---:|---:|---:|
| Previous split schedule | 2 | 50.42 | 41.16 | 35.33 |
| A · 2.5 MiB router only | 1 | 50.11 | 41.15 | 35.27 |
| B · 2.5 MiB router then shared gate/up | 3 | 50.62 | 41.16 | 35.30 |
| Full 3.75 MiB router then shared gate/up | 2 | 50.61 | 41.40 | 35.26 |

All arms returned identical reviews in 516 passes with 1,020 accepted
predictions. Operation streams matched across ranks and both ranks had
zero swap. With zero expert reads B saved 0.307 s versus A and 0.116 s
versus the previous split schedule. With 22.245 GiB of expert reads
per rank, mean decode times for the three schedules were within 0.018 s.

Across 440 matched warm four-row layer visits per rank, adding gate/up
prefetch delayed the routing IDs by 4 µs on each Spark. The gap from
route packet completion to routed execution grew by 25 and 27 µs.
Shared gate/up then ran 190 and 180 µs faster, and the routed kernel
itself ran 38 and 53 µs faster. Measured from normalized input readiness
to completion of the expert sum, B saved 8 and 20 µs per layer on the
two Sparks. These intervals overlap. On 169 matched miss layers the
first worker read moved 8 µs earlier and 6 µs later respectively
(median paired differences). The consistent gain was in warm expert
execution. Physical DRAM traffic at router launch was unmeasured.

The final control kept B's release point, layer-zero treatment and shared
gate/up spans. It extended the router prefix from 256 to all 384 rows and
included the router bias where present. In the two comparisons, ordered
prefix/full and full/prefix, the full router saved 325 and 106 ms on the
streamed review. Its read-free decode took 23 ms longer in the first pair
and 4 ms less in the second. Both completed the same work and issued
the same expert reads. The full-matrix schedule is selected for TP2
serving. These measurements leave the source of its small streamed saving
open. Warp progress at router launch measures how much prefetch has
completed by the first consumer CTA. Later CTAs can still use a cache
line that arrives after that timestamp.

### Four-block selection of the attention index

On the earlier four-row verifier trace, compressed attention already
launched 128 blocks and window attention launched 32. The index selector
launched four blocks, one per row. The candidate-block selector occupied
about 116 µs once per pass and the final entry selector about 49 µs at
five sites. Halving both durations predicted up to 0.18 ms saved per
four-row target pass on that trace, provided the selected entries became
available to attention earlier.

The new selector assigns four cooperating CUDA blocks to each query row
at verification widths four through six. Each block scans a contiguous
part of the score keys. The blocks combine radix histograms in shared
memory to find the exact top-k threshold. Each block then compacts its
winners in input order and uses the preceding blocks' counts to place
them in the output. The scorer already emits keys in ascending logical
entry order, with the ID encoded in each score key to break ties. This
removes the previous pairwise rank sort of up to 2,048 winning IDs.
The selector runs as a single captured kernel and uses the existing key
workspace. Other row counts use the original selector.
`DGPP_CSA2_CLUSTER_SELECT=0` selects the original path at every width.

With the deployed score kernels, the graph replay below includes candidate
scoring and selection followed by listed scoring and selection. Each cell
is the mean of two warm replay medians in opposite run orders on Spark 2.
The benchmark checks selected IDs and counts against a host sort.

| Visible entries | One block per row | Four blocks per row |
|---:|---:|---:|
| 24,576 | 205 µs | 72 µs |
| 114,688 | 333 µs | 175 µs |
| 225,280 | 726 µs | 506 µs |

The focused C1 serving comparison used a 194,397-token tool-enabled source
review, capped each continuation at 768 output tokens and ran two fresh
starts per binary in control/candidate/candidate/control order. Both
binaries used the working tree based on `f5695755`, with the full router
window and shared gate/up. The control was `2f56eb630335` and the cluster
build was `57d2f2bc4f1c`. Each start primed the prompt with one output
token, then served three continuations. The first continuation read
20.364 GiB of expert weights per rank and the other two read zero.
All produced identical text, with 500 accepted proposals in 267 passes.
The ranks' operation streams matched within each start and both ranks
had zero swap.

| C1 metric | Original | Four-block selector |
|---|---:|---:|
| Read-free engine decode, tok/s | 45.08 | 45.34 |
| Streamed engine decode, tok/s | 33.79 | 34.02 |
| Cold prefill with zero cached tokens, s | 122.13 | 122.28 |

The two warm paired savings were 76 and 119 ms per continuation,
averaging 0.365 ms per verification pass across the observed mix of
widths. The streamed savings were 70 and 234 ms. Cold prefill uses a
different selector.

A separate two-rank capture used the same 194,397-token prompt, 48 output
tokens and a diagnostic expert budget 4 GiB smaller per rank. Both arms
returned the same output in 18 passes with 29 accepted proposals and zero
expert reads during the measured request. Sixteen passes used four rows
and two used five. These are means for the matched four-row passes.

| Interval | Spark 1, original → cluster | Spark 2, original → cluster |
|---|---:|---:|
| Candidate-block selection | 197 → 41 µs | 198 → 42 µs |
| Five final entry selections combined | 229 → 118 µs | 232 → 119 µs |
| Source-layer scoring start through attention finish | 657 → 475 µs | 640 → 493 µs |
| Same start through the attention residual | 874 → 737 µs | 899 → 721 µs |
| Full target pass | 55.73 → 55.57 ms | 55.77 → 55.56 ms |

The attention residual was ready 137 and 177 µs earlier in the source
layer. Across the four later indexed layers, listed scoring through
attention finish saved another 85 and 122 µs in total per pass on Sparks
1 and 2. The row widths, overlaps and endpoints differ between the
short diagnostic and the full-budget uninstrumented continuation.

### Plain attention indexers on long decode requests

Layers 2, 8 and 14 of Flash-1017 rank individual entries in a
two-to-one compressed index. A verification pass at 194,397 tokens
scans about 97,200 entries per query at each site. On the preceding
build, four-row scoring and selection took 936–946 µs per site across
the two ranks. Reaching 610 µs would save about 1 ms over the three
sites per pass, provided attention could consume the IDs sooner.

The tiled path feeds the 32 FP8 query heads and each 128-entry key tile
to the existing tensor-core scorer. It resolves each request's page
table and writes one score key per logical entry. The four-block
selector then emits the top IDs in ascending entry order. Both launches
run in the decode graph, using the existing DSA key workspace. The path
covers widths four through six. Other widths use DSA, and
`DGPP_CSA2_PLAIN_MMA=0` selects DSA at every width. The key retains
the logical ID for tie breaking. Tensor-core accumulation can round a
near-tied score differently from the scalar dot product.

A GB10 graph replay measured scoring plus selection with top-512,
permuted 64-entry pages and the checkpoint's compression ratio. Each
cell is the mean of two warm medians in reversed order (20 repetitions
per median). The IDs and counts matched a host sort of the scalar
scorer's keys at every measured shape.

| Token context | Query rows | DSA, µs | Tiled, µs |
|---:|---:|---:|---:|
| 24,576 | 4 | 144 | 33 |
| 114,688 | 4 | 565 | 123 |
| 194,397 | 4 | 940 | 197 |
| 194,397 | 5 | 1,140 | 216 |
| 194,397 | 6 | 1,344 | 234 |
| 225,280 | 4 | 1,078 | 229 |

The two-Spark C1 serving comparison used the same frozen 194,397-token
tool-enabled review as the cluster-selector test. The control was
`57d2f2bc4f1c` and the tiled build was `bd681d12b0f8`, both from the
working tree based on `f5695755`. Four fresh starts ran in
control/tiled/tiled/control order. Each start primed the prompt with one
output token. The following three 768-token continuations produced
identical text in 267 passes with 500 accepted proposals. Expert reads
matched on each rank, the two ranks agreed on their operation stream
within each start, and both processes had zero swap.

| C1 metric | DSA | Tiled |
|---|---:|---:|
| Decode with zero expert reads, tok/s | 45.30 | 47.66 |
| Decode with 20.364 GiB of expert reads per rank, tok/s | 33.87 | 35.21 |
| Cold prefill with zero cached tokens, s | 122.14 | 122.44 |

The two paired read-free savings were 857 and 826 ms per continuation,
averaging 3.15 ms per engine decode pass. The streamed savings were
791 and 931 ms. Prefill uses a separate path.

The two-rank Nsight comparison used the same 48-token continuation at
194,397 tokens, a diagnostic expert budget 4 GiB smaller per rank, and
zero expert reads on the measured request. Both builds returned the
same text in 18 verification passes with 29 accepted predictions.
Sixteen passes used four rows. At each of the three plain sites, the
following means start at the beginning of index scoring. The target-pass
row covers the entire model verification.

| Four-row interval | Spark 1, DSA → tiled | Spark 2, DSA → tiled |
|---|---:|---:|
| Selected entry IDs ready | 936 → 220 µs | 946 → 221 µs |
| Attention output ready | 1,011 → 291 µs | 1,019 → 288 µs |
| Attention residual ready | 1,251 → 508 µs | 1,237 → 514 µs |
| Complete target pass | 55.57 → 52.83 ms | 55.56 → 52.83 ms |

Thus 2.16–2.19 ms per four-row pass reached attention finish across
the three sites. The full-pass saving also includes differences elsewhere
in the pass. Two five-row passes showed 1,142 → 240 µs and
1,154 → 244 µs per selection on the respective ranks. The replay and
serving parity checks cover the sampled inputs and completions.

### From the last SSD read to the first use of a missing expert

The earlier two-rank trace of build `2f56eb630335` includes a streamed
48-token continuation after a 24,590-token prompt. Each rank encountered
169 target-layer calls with file reads. In 62 of those calls exactly one
expert came from disk. The read log identifies its layer and all 18 distinct
512 KiB records. On both ranks the first routed wave was already finished
when the last read returned. The second wave used the reconstructed expert
after its two payload and two scale-packing kernels. Measuring these calls
avoids ambiguity about which expert a routed kernel executed.

| Interval, median across the 62 layer calls | Spark 1 | Spark 2 |
|---|---:|---:|
| First chunk read returns to last chunk read returns | 1,632 µs | 1,595 µs |
| Last read returns to first packing kernel starts | 138 µs | 99 µs |
| Two payload and two scale packs, elapsed | 88 µs | 87 µs |
| Last pack ends to missing expert starts | 12 µs | 11 µs |
| Last read returns to missing expert starts | 240 µs | 199 µs |

These endpoints use worker `pread` and GPU timestamps on the same rank.
Individual medians need not sum to the median total. The first packing
kernel started a median 1.5 and 1.7 µs after the service thread entered its
CUDA launch. Before that launch, the service thread waited on a condition
variable and issued CUDA calls for staging. The packing stream spent only
12 and 10 µs executing its final scatters between the last read and packing.
The recordings include worker trace writes and OS runtime instrumentation,
so these intervals give a target for a lighter-weight measurement in the
current service. Testing an expert image in execution layout could remove
the per-miss pack. Its effect on SSD bytes and on time through the expert
sum and cross-rank reduction would need measuring.

### Two or four K splits for the TP2 decode output projection

The four-split experiment kept the eight-warp `wo_b` kernel, weights,
output tiles and reduction. The target was 10 µs per layer through the
tensor-parallel fold, or 0.40 ms per 40-layer verification pass. The
added partitions change the FP32 summation order. In the 40-layer,
four-row GB10 graph replay, 969 of 819,200 BF16 output values changed,
with relative L2 error 0.000086. Across 12 rotating-order rounds the
median `wo_a` plus `wo_b` time was 171.40 µs with two splits and
171.10 µs with four. All 18 GEMV GPU tests passed.

Two Sparks served a frozen 194,397-token tool-enabled review at C1.
Four fresh starts ran in two/four/four/two order. The opening control
used production binary `bd681d12b0f8`. Both four-split runs and the
closing two-split control used `3a5ab6d61131` from the working tree
based on `f56957550a87`. Each start primed with one output token and
then served three 768-token continuations. Within each split setting,
the responses, accepted proposal counts and expert reads repeated
exactly. Rank operation streams matched within each start and both
ranks reported zero swap.

| C1 metric | Two splits | Four splits |
|---|---:|---:|
| Engine decode with zero expert reads, tok/s | 47.63 | 45.69 |
| Engine decode with expert reads, tok/s | 35.04 | 35.04 |
| Expert reads on the streamed continuation, GiB per rank | 20.364 | 17.473 |
| Cold prefill with zero cached tokens, s | 122.31 | 122.17 |
| Decode passes per 768-token continuation | 267 | 286 |
| Accepted proposals | 500 | 482 |

Four splits changed the greedy response after 221 identical characters.
The average read-free pass took 58.70 ms versus 60.31 ms with two splits,
but the changed continuation required 19 additional passes. Aggregate
time per pass on these different trajectories cannot isolate a projection
saving. The normal service retains two splits.

A separate two-rank Nsight capture used the same 48-token opening and
4 GiB less expert cache per rank. Both settings produced identical text
with zero expert reads. Two splits used 18 verification passes and four
used 17, so the averages below compare equal verification widths rather
than assuming equal per-pass work. The observed grids were 80 × 2 and
80 × 4. Sixteen control passes and fifteen candidate passes had four rows.

| Four-row layer mean, from `wo_b` launch | Spark 1, two → four | Spark 2, two → four |
|---|---:|---:|
| Projection kernel ends | 104.6 → 103.0 µs | 103.8 → 105.2 µs |
| Local split reduction ends | 106.5 → 105.0 µs | 105.8 → 107.1 µs |
| Tensor-parallel fold ends | 139.9 → 149.9 µs | 139.8 → 136.1 µs |
| Attention residual ready | 145.5 → 156.0 µs | 145.6 → 143.8 µs |

The fold moved in opposite directions on the two ranks. Neither the
single-GPU producer/consumer replay nor the two-rank trace supports
the predicted 10 µs saving per layer. The differing acceptance in the
short and long continuations also precludes a general claim about the
effect of four splits on speculation quality.

### Reading MXFP4 experts in execution layout from local SSD

The previous single-miss trace exposed 87–88 µs of GPU packing per loaded
expert after the SSD returned its final chunk. Removing that work would
save about 0.20 s on a 2,317-miss continuation if every miss were exposed
and each saved that median time. The complete time to the routed kernel
also includes waiting for the read, publishing its address and combining
results across ranks.

The native image writes each rank's complete W13 codes and scales followed
by its W2 codes and scales in the b12x reader's order. Conversion uses the
same GPU packer as runtime admission and checks every source scale for
lossless four-bit encoding. A record contains 9,123,840 useful bytes and
2,048 bytes of direct-I/O padding. Both ranks have 15,360 records, one
per routed expert and layer. Each native image occupies 130.548 GiB,
including its index, versus 135.016 GiB for the canonical chunk image.
This changes the transfer size without changing the 4.125-bit in-memory
weights or the precision of activations and accumulation.

The serving comparison kept eight workers, twelve execution slots and
the same cache budget. Fifteen whole-expert staging buffers and the old
256 chunk buffers both leave capacity for 11,704 resident expert shards
per rank. A missed expert can now run after one full-record read and a
copy to its execution slot. The reserved single-miss admission path copies
directly to the final cache slot before publishing its binding.

A native/canonical/native C1 comparison used fresh starts of the same
binary `6ed85ce13e8f` from the working tree based on `f56957550a87`.
The cold review had 194,397 tokens and zero prefix hits. Every subsequent
768-token continuation produced identical text, took 267 passes and
accepted 500 predictions. The ranks agreed on their operation stream at
each boot and reported zero process swap.

| C1 review metric | Canonical | Native, first boot | Native, second boot |
|---|---:|---:|---:|
| Streamed engine decode, tok/s | 34.61 | 35.25 | 36.06 |
| Read-free engine decode, tok/s | 47.90 | 48.21 | 48.04 |
| Cold prefill, s | 126.41 | 123.35 | 120.48 |
| File reads per rank on streamed continuation | 11,579 | 2,317 | 2,317 |
| Expert bytes read per rank on streamed continuation, GiB | 20.364 | 19.693 | 19.693 |
| Runtime native pack counter per rank on streamed continuation | 4,041 | 0 | 0 |

The two streamed continuations saved 0.40 and 0.89 s relative to the
canonical boot. Changing the on-disk representation also changed I/O
granularity, scale checking and cache admission. Older canonical cold
prefills on the same prompt took about 122 s, within the range of the two
new cold runs. The two-Spark deployment uses the native image.

On disk the FP4 codes and shared scale nibbles use exactly 4.125 bits
per routed weight. Including record padding, the index and the header,
each 140,174,626,816-byte rank image uses 4.125955 bits per weight.

A short two-rank capture of the streamed 24,590-token coding request
found the same 62 single-miss target-layer calls per rank as the earlier
canonical trace. With native records, the median final worker read return
to first execution of that expert was 317 µs on Spark 1 and 311 µs on
Spark 2. The earlier chunked image took 240 and 199 µs respectively.
Incremental chunk assembly could overlap outstanding reads. With one
native record, the full 9,123,840-byte staging copy starts after the
read completes and took about 155 µs per rank in the new trace. The
packing kernels disappeared. These are rank-local diagnostic intervals
with file tracing enabled. The uninstrumented serving comparison above
measures the net benefit across the whole continuation.

### First decode use from a mapped native-image read buffer

The predicted saving was up to 155 µs between the last SSD read and the
first routed kernel per fully exposed miss, or 0.36 s if all 2,317 misses
saved that interval. On GB10 the GPU can consume the packed record at its
registered I/O address. This permits first use before copying an admitted
record to its final cache slot. The staging buffer remains owned until both
consumers finish. Multi-miss admissions also avoid the scratch-to-cache copy.
The model arithmetic, on-disk image and cache budget stay the same.

Four fresh starts on two Sparks served the frozen 194,397-token review at
C1 in copied/mapped/mapped/copied order. The opening control used production
binary `6ed85ce13e8f`. The other three used `8f178c938857` from the working
tree based on `f56957550a87`. Each cold request had zero cached tokens.
All twelve 768-token continuations produced identical text in 267 passes
with 500 accepted proposals. The operation streams agreed between ranks
within each boot and both processes reported zero swap.

| C1 review metric | Copied A | Mapped A | Mapped B | Copied B |
|---|---:|---:|---:|---:|
| Engine decode with expert reads, tok/s | 36.20 | 36.06 | 36.01 | 35.91 |
| Engine decode with zero expert reads, tok/s | 48.02 | 47.96 | 47.90 | 47.88 |
| Cold prefill, seconds | 119.96 | 120.54 | 120.90 | 121.03 |
| First uses from mapped staging per rank | 0 | 2,317 | 2,317 | 0 |
| Additional scratch-to-cache copies per rank, GiB | 8.693 | 0 | 0 | 8.693 |

All streamed continuations read 19.693 GiB and copied 19.688 GiB out of
staging per rank. All 2,317 missed experts were admitted. Mapped decode
took 79.4 ms longer in the opening pair and 57.8 ms less in the closing
pair. These runs resolve the reduction in traffic. They leave the effect
on whole-request decode speed inconclusive.

Two-rank Nsight captures on `8f178c938857` followed the same short coding
request with 4 GiB less expert cache per rank. Each rank supplied 62
single-miss and 107 multi-miss target-layer calls for each setting. The
figures below are medians of rank-local intervals in µs.

| Single-miss interval | Spark 1, copied → mapped | Spark 2, copied → mapped |
|---|---:|---:|
| Final worker read return to first missing-expert launch | 306 → 177 | 321 → 171 |
| Missing-expert kernel duration | 349 → 532 | 354 → 529 |
| Retention copy overlapping that kernel | 0 → 294 | 0 → 292 |
| Final read return to expert sum complete | 693 → 740 | 700 → 723 |
| Final read return to TP fold complete | 812 → 889 | 777 → 800 |

On multi-miss layers the final missing-expert kernel finished about 54 µs
earlier relative to the last read on paired layers on both ranks. The
interval from that kernel's end to the expert sum grew from 32 to 231 µs
on Spark 1 and from 140 to 195 µs on Spark 2. The initial implementation
publishes cache bindings behind the retention stream. This puts a copy on
the current layer's dependency chain even though a newly admitted expert
belongs to that layer and can next be selected in the following pass.

The follow-up binary `d7e59d312865` orders the retention copy after the
routed kernel on a graph-serviced miss. The graph can publish the binding
and consume the layer's expert sum while that copy runs. The next walk
joins outstanding payload transfers before it can reuse those bindings.
The predicted recovery was the part of the 173–179 µs single-miss kernel
penalty caused by running the retention copy at the same time.

In a third paired-rank capture, retention overlap with the single missing
expert fell to zero on both Sparks. The kernel took 500 and 511 µs, down
from 532 and 529 µs, and still above the copied kernels' 349 and 354 µs.
The final read to first use took 160 and 170 µs. The read to expert sum
took 688 and 705 µs, within 6 µs of the copied medians. Read to TP fold
took 748 and 768 µs. The controlled change explains part of the longer
kernel duration. The capture cannot separate the remaining effects of
reading the mapped allocation and of cache state after the incumbent copy.

With multiple misses, the last kernel finished 160 and 85 µs earlier
relative to the final read in the median paired layer versus copied.
The first binding-table transfer was submitted by the CPU a median 138
and 162 µs **after** that kernel finished. The median interval from the
kernel's end to the sum was 339 and 349 µs. Overall, from final read to
TP fold, the paired layers took a median 76 and 59 µs longer. This
identifies a separate opportunity in multi-expert admission and binding
publication. The trace locates the host delay but does not apportion it
among planning, bookkeeping and CUDA API work.

The follow-up serving comparison used the preceding closing control as
its opening baseline. The two mapped boots and the final copied boot
used `d7e59d312865` with the same frozen review and request sequence.
Responses, acceptance, reads and admissions matched the first comparison.
Both processes again reported zero swap and each pair of rank operation
streams matched.

| C1 review metric | Copied | Mapped, ordered A | Mapped, ordered B | Copied |
|---|---:|---:|---:|---:|
| Engine decode with expert reads, tok/s | 35.91 | 35.99 | 35.87 | 35.92 |
| Engine decode with zero expert reads, tok/s | 47.88 | 47.86 | 47.94 | 47.91 |
| Cold prefill, seconds | 121.03 | 120.33 | 120.76 | 120.90 |

With the retention copy ordered after first use, the streamed continuation
saved 47.1 ms in the first pair and took 31.1 ms longer in the second,
out of 21.35 s. Both mapped implementations eliminated 8.693 GiB of
additional copying per rank. Neither produced a repeatable C1 decode
improvement. The two-Spark service retains the copied native-image path
on `6ed85ce13e8f`. Mapped execution with ordered retention is opt-in.

### Planning multi-expert decode admissions during SSD reads

The target was the host interval between the last missing-expert kernel
and submission of the first updated binding table. The ordered mapped
capture put that interval at 138 and 162 µs on the two ranks. With copied
first use the same medians were −74 and +105 µs. A negative value means
the host had already submitted the update when the kernel finished. The
prediction was to recover roughly 100–150 µs on exposed multi-miss layers,
provided the rank on the critical path could pass the saving through to
the expert sum and TP fold.

Previously, after submitting the missing experts, the engine proposed,
validated and committed a full residency plan separately for each expert.
For equal-sized native records with fixed load costs, the victim scores
stay constant throughout a wave. A positive cooldown prevents newly
admitted experts from being evicted within that wave. The engine now
submits all demand reads, finds the cheapest eligible donors in one scan
and applies the original admission threshold and expert-ID tie break in
demand order. A rejected demand leaves its donor available to the next
one. The engine records the changed bindings after the GPU work has been
submitted. On the copied path an admitted record goes straight from
staging to its reserved final slot. Mapped first use retains its existing
reader fence. Ineligible waves, single-miss decoding and prefill retain
their existing planning paths.

Six fresh starts on two Sparks ran the same 194,397-token tool-enabled
review at C1. The order was production, copied candidate, mapped candidate,
mapped candidate, copied candidate, production. The production control was
`6ed85ce13e8f`. Both candidates used `b4ed07c24ea4`, built from the working
tree at `f56957550a87`. Each start had zero prefix hits on cold prefill,
one streamed continuation and two read-free continuations. All eighteen
768-token responses matched, with 267 passes and 500 accepted proposals
each. Both ranks had zero process swap and matching operation streams at
every boot.

| C1 review metric, first / second boot | Production | Wave planning, copied | Wave planning, mapped |
|---|---:|---:|---:|
| Engine decode with expert reads, tok/s | 36.04 / 35.86 | 36.19 / 36.18 | 36.02 / 35.92 |
| Engine decode with zero expert reads, tok/s | 47.99 / 47.82 | 47.84 / 47.78 | 47.87 / 47.82 |
| Cold prefill, seconds | 119.89 / 121.26 | 120.86 / 120.55 | 121.22 / 121.50 |

Each streamed run read 19.693 GiB and admitted the same 2,317 expert
records per rank. Both candidates planned 391 multi-miss waves and
eliminated the control's 8.693 GiB of scratch-to-cache traffic per rank.
The copied candidate saved 90.0 and 192.9 ms of engine decode time in
the paired comparisons (0.42% and 0.91% more tokens/s). The corresponding
whole-request wall times were 21.779 → 21.667 and 21.906 → 21.672 s.
The read-free controls were slightly slower on the candidate; that path
never invoked the wave planner. Cold prefill moved in opposite directions.

Separate two-rank Nsight captures used the same 24,590-token coding probe
and 4 GiB less expert cache per rank. Each trace matched the prior probe's
output and 107 multi-miss layer calls on each rank. Table submission is
the CPU start of the first binding-table copy relative to the end of the
last missing-expert kernel on the service stream. The sum interval ends
when the combined expert output is ready. The last column reports the
median of per-layer paired savings through the TP fold.

| Path and rank | Table submission, old → new, µs | Expert end to sum, old → new, µs | Final read to TP fold, µs saved |
|---|---:|---:|---:|
| Copied, Spark 1 | −74 → −583 | 32 → 25 | 288 |
| Copied, Spark 2 | +104 → −606 | 140 → 25 | 253 |
| Mapped, Spark 1 | +137 → −571 | 339 → 26 | 332 |
| Mapped, Spark 2 | +162 → −547 | 349 → 25 | 332 |

On each candidate the CPU submitted the table before the expert finished
in all 107 cases on each rank. This removed the late submission observed
with mapped first use. Direct-to-cache copies also removed the incumbent
copied path's second transfer, so its speedup includes both changes.
The two-Spark service runs `b4ed07c24ea4` with copied first use and native
MXFP4 records. The scoped comparison measures C1.

### Concurrent decode shapes on the two-Spark MXFP4 deployment

The eager verifier packs each active slot's fed tokens into contiguous
rows, then passes request IDs and span offsets separately to attention and
rollback. Two surviving slots can use the same execution shape whether their
physical IDs are adjacent or seven slots apart. KV blocks stay with the
slot. A target row contributes six routed assignments. Reuse depends on
how many assignments in the same layer select the same expert and fit in
one tile. A DSpark pass with five proposals per request has 48 rows at C8,
60 at C10, 66 at C11 and 96 at C16. Actual feeds can be shorter or include
history proposals.

For a native-layout MXFP4 target, `DGPP_MX_GROUPED_WIDE_VERIFY=1` selects
the existing grouped tensor-core chain above the 64-row b12x capacity,
through the allocated decode width. It keeps decode demand and cache
accounting. With the streaming template's native prefill kernels this path
quantizes expert inputs to FP8. It can consume the prepared resident
weights over the entire group. Host route synchronization still applies.
The predicted saving is the exposed time spent unpacking canonical experts
and rereading their weights across row tiles, less grouping and activation
conversion. The magnitude depends on the live route distribution. This
candidate has no matched serving result yet.

For the width comparison use `scripts/timed_load.py` with
`--concurrency 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16` on the same warm
prompts and deployment with the candidate off and on. Record engine decode
tok/s, actual live requests and target rows per pass, unique expert counts,
expert reads and acceptance. Compare valid tool names and arguments and
passing code tests on matched requests. The CUDA fixture
`dsv41_decode_packs_sparse_slots_at_every_live_width` compares logits and
rollback continuations across physical slot assignments, including an
eight-request batch dropping immediately to two. It exercises slot mapping
on a small model. Production arithmetic and task quality require the full
checkpoint comparison.

### Bounded prefill ahead of batched decode, two Sparks (2026-11-24)

The scheduling prediction came from the pre-deployment queue. With two active
requests, mixed intervals processed 943 prompt tokens/s versus 1,242 during
prefill-only intervals. Recovering the entire difference on a matched workload
would save about 24% of the prefill wall. That prediction depends on the extra
decode passes batching efficiently enough to repay the lost overlap.

A focused C8 serving comparison used the working tree based on `f56957550a87`,
binary SHA-256 `dcc557335e435fe9451f2b612964ba658e9dbfb947a0b82c4ed93edfd87ffffc`
on both ranks, MXFP4, park admission and a private HTTP listener. Each policy
received the same requests with prefix caching disabled. All input tokens were
computed. Both policies ran one eight-request warm-up before the short repeats.
The heavier pair followed those repeats on the same boot. The short cohort had
33,917 prompt and 768 output tokens. The heavier cohort had 96,067 prompt and
3,084 output tokens, with individual prompts up to 44,600 tokens. All requests
reached the intended token cap. Repetitions used distinct case identifiers.

| C8 workload and policy | Cold-input prefill engine seconds, mean | Decode tok/s inside steps | Whole cohort wall seconds, both repeats | Longest visible decode gap |
|---|---:|---:|---|---:|
| Short, mixed | 18.13 | 33.81 | 24.57 / 24.08 | 0.91 s |
| Short, prefill first | 14.02 | 91.67 | 22.58 / 22.10 | 2.03 s |
| Heavier, mixed | 50.72 | 35.81 | 86.63 / 88.21 | 0.91 s |
| Heavier, prefill first | 39.22 | 70.46 | 81.98 / 83.88 | 2.11 s |

Mixed steps count toward both phase clocks. Cohort wall measures completion
of all eight streams. The roughly 23% prefill saving became 5–8% shorter
cohort wall once ordinary decode paid for the work previously overlapped.
Speculative acceptance and output text changed across schedules. Four of 32
matched greedy outputs were byte-identical. The content comparison does
not establish a quality ranking. A separate C16 smoke test observed 16 active
requests and returned the correct named tool and city argument on all 16.

The final policy uses a fixed 4,096-token prefill budget. After one quantum,
a partial batch gets one ordinary speculative decode pass. Eight ready
decoders (or the engine’s smaller capacity) can take a burst of eight passes.
When every reader finishes, ready decoders continue without waiting. An
earlier version gave partial batches the full burst. On the short cohort
it averaged only 1.8 decoding requests per pass and took 27.48 / 27.91 s.
Allowing eight adaptive prefill quanta between those bursts increased the
maximum warm gap to 4.89 s. Serving one partial-batch pass with two adaptive
quanta recovered most of the loss at 25.02 / 24.40 s. The controller still
used about 980 prompt tokens per prefill step on the heavier run. Moving to
the full-sized quantum gave the measured improvement above. The configured
wait counts work quanta, so SSD stalls can extend the wall-clock gap.

### Adjacent expert tiles and direct top-six IDs on TP2 (2026-11-24)

On the captured C8 target routes, 714,720 assignments formed 210,872 expert
groups and 237,550 eight-row tiles. The upper bound from loading each distinct
expert once is 11.23% of logical tile payload. Pairing adjacent tiles can
remove 8.37%. Keeping split-K tails on the original schedule gives 8.29%.
These counts describe the weight operands requested by the kernel. L2 can
already satisfy part of a second request for the same stripe.

The paired specialization uses the upstream sixteen-row reader when two
adjacent tiles of the same expert both own their whole K reduction. The first
CTA processes both sets of rows from one staged weight stripe. The second
scheduled tile skips the work. Single tiles retain the production eight-row
kernel path, and both projections keep the same grid barriers. At a forward
width of eight or less, the host selects the base grouped kernel before graph
capture. The experiment kept the 4.125-bit expert image, BF16 activations,
FP32 routed slots, independent miss waves and shared-expert stream.

The alternate small-forward kernel consumes the six expert IDs in token order
and skips the GPU histogram and route sort. It uses one weight stream per
assignment. The production slot reduction joins the independent expert waves
with the shared expert. Direct routing covers one through six forward rows.
These were sufficient for every C1 verification pass in the trace.

The kernel-only prediction, weighting a stratified route sample by observed
forward width over 40 layers, was a 2.2 ms saving per C8 pass for pairing and
a 9.5 ms penalty per C1 pass for direct routing. A second graph replay timed
GPU route preparation through the final weighted sum. The four-stage paired
reader projected a 1.5 ms C8 saving and the five-stage reader projected 1.0 ms.
All 36 sampled wide forwards gave bitwise-identical FP32 routed slots with
each paired reader. Assembling a device-resident wave and the complementary
host-serviced wave reproduced the one-wave result. The weights and scales
in this replay were synthetic and the routes came from serving. Reproduce
with `mxfp4_backend_bench --route-tiles ROUTES` using a line of six expert IDs
per token for each complete layer invocation. Both optional AOTs must be built.

In the uninstrumented short serving comparison, both ranks used working-tree
revision `f56957550a87` plus the route changes, binary SHA-256
`80699d4397abdd6521fe0e7ad934ce50d6369a4e7b930fdf63f9ae2322546350`.
The listeners ran privately with the production MXFP4 streaming and prefill
configuration. Each fresh boot received the same warm-up, then three C1 and
three C8 cohorts with all prompt tokens computed and 192 output tokens per
request. Rank operation streams agreed within each boot and both rank
processes had zero swap. These are targeted engineering comparisons.

At C1 the grouped control medians were 45.79 and 45.76 engine decode tok/s.
Direct routing gave 34.81. Accepted predictions per draft round fell from
2.075 to 1.447. In a separate instrumented repeat, four-row verification
took 54.07 ms grouped and 64.59 ms direct at the median. Direct routing lost
both kernel time and accepted output per pass.

At C8, pooling emitted decode tokens and engine decode time across the three
short cohorts gave 82.23 and 82.30 tok/s on the two grouped boots and 82.31
with pairing. The respective median cold-input prefill clocks were 11.79,
11.91 and 11.83 seconds per cohort. The paired boot averaged 6.40 live
requests per step and 1.988 accepted predictions per round. The grouped boots
averaged 6.50 live requests and 2.039 or 2.077 accepted predictions per round.
All eight two-turn directory-tool tasks completed correctly on each boot.

An instrumented C8 repeat staggered the eight arrivals in a fixed order.
At 48 verification rows, two grouped cohorts had median target-forward
times of 258.31 and 252.24 ms, against 261.57 and 254.04 ms with pairing.
The first dependent pick took 0.30–0.31 ms grouped and 0.36–0.38 ms paired.
The target-forward clock includes routed work, SSD service, dense kernels
and rank communication. Forward width alone does not fix the selected
experts or their residency.

A longer comparison on the final binary, SHA-256
`40e50e9520f64aef5d9bdc7def3d72b40024e6152f6c5f3e57e9fb6b212d639e`,
disabled timing instrumentation, staggered arrivals by 25 ms in agent order,
and raised the output limit to 384. Two cohorts per policy each computed
26,622 input tokens and produced 3,072 output tokens. All 16 matched response
messages were identical. Each cohort took 172 decode steps and accepted
1,912 draft tokens in 1,164 request rounds. The respective cohorts also
matched in their rank-zero expert read counts, 3,351 and 5,111.

| C8 reader | Engine decode tok/s, first / second cohort | Pooled engine decode tok/s | Cold-input prefill seconds, first / second cohort |
|---|---:|---:|---:|
| Grouped eight-row | 69.05 / 70.07 | 69.56 | 11.05 / 13.86 |
| Paired wide | 69.77 / 70.65 | 70.21 | 11.07 / 13.89 |

Pairing reduced mean decode-step time by 2.68 ms and 2.09 ms, consistent
with the route replay. The pooled gain was 0.94% across the two longer
cohorts. Both ranks again had zero process swap and matching operation
streams within each boot. The public TP2 service selected `paired` with
four copy stages in the sixteen-row reader. It uses the existing grouped
kernel at C1 on the observed four- to six-row verification shapes.
