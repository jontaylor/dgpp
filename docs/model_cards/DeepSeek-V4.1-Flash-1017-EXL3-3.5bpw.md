# DeepSeek-V4.1-Flash-1017 EXL3 3.5 bpw on DGPP

This documents how DGPP, a C++/CUDA inference engine for DGX Spark, serves
[LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw),
an EXL3 trellis re-pack of
[DeepSeek-V4.1-Flash-1017](DeepSeek-V4.1-Flash-1017.md) made with
exllamav3 1.6.2 (revision `04a492fc`, 44 shards, 239.9 GiB). The engine
decodes the trellis itself inside its projection kernels: no
dequantization pass, no intermediate checkpoint, the pack as published.
The port's plan, format contract and record are in
[docs/deepseek_v41_flash_exl3_plan.md](../deepseek_v41_flash_exl3_plan.md).

## The checkpoint, as loaded

Every projection of the model — attention (`wq_a`, `wq_b`, `wkv`, the
per-group `wo_a.slice.g`, `wo_b`), the indexer's `wq_b` and `wk`, the
compressors, the routed and shared experts, the Engram projection, the
DSpark drafts' projections and experts, the lm head — is one EXL3 matrix:
a `trellis` of int16 words (`[K/16, N/16, 16 × bits]`, a 16 × 16 tile of
trellis-coded values per entry), an input scale vector `suh` (f16, per
input channel) and an output scale vector `svh` (f16, per output channel),
under the `mul1` codebook (its marker tensor is checked at load). The bit
widths come from the pack's `exl3_k_map.json`, which the config parser
requires beside `config.json`:

| Class | Bits |
|---|---|
| Routed experts, layers 0–9 and 30–39 | 4 |
| Routed experts, layers 10–29 | 3 |
| Shared experts, attention, compressors, indexer `wq_b`, Engram `wkv`, drafts, head | 6 |
| Indexer `wk` | 8 |

The tensors that are not matrices changed dtype in the re-pack: the
routers, `weights_proj`, the Markov head and the confidence head are f16,
`gate.bias` is f16, the Engram gate weights are f32. The loader takes an
f16 or f32 native only when its value is exactly representable in the
engine's bf16 form (it checks every element and refuses otherwise); the
f16 biases and confidence head are widened to f32. The pack ships no
Engram tables: the deployment names the base release through
`engine.engram_source`, and the loader admits only the two table tensors
from that snapshot (its Engram hash sidecar serves too). Everything else —
tokenizer, prompt renderer, DSML tool calls, the cache formats — is
V4.1-Flash-1017's.

The binding census on the published pack (`dsv41_bind_check`, headers
only): 192,495 tensors matched with their dtypes and shapes, nothing
unexpected, and exactly the four Engram table tensors missing — the ones
the base release supplies.

## Request-based expert residency on prepared TP2 shards

In each rank’s `dgpp_exl3_resident.json`, the existing `resident` list seeds the
cache and sets each layer’s slot count. Set the optional `request_window_seconds`
to a positive integer on both ranks to enable online replacement. For example,
`300` counts requests seen in the past five minutes. An omitted or zero window
selects the fixed placement.

Each target layer counts distinct requests that selected an expert during the
window. More rows or verification passes from the same request refresh its last
use. A demanded expert can replace an idle resident with a lower count. Ties
preserve placement, and all experts in the current batch retain their slots
until execution finishes. Promotions reuse the layer’s existing device storage.
Each layer keeps its original capacity. The policy follows the router’s exact
choices and applies only to target routed experts. The prefill and decode
staging summaries report cold expert calls,
file bytes staged (including filesystem-cache hits) and promotions.

### Cold expert transfers during decode

In the mapped transfer path, the serving thread prepares the selected file ranges and a GPU
kernel copies the packed projections directly into execution or resident
storage. Adjacent ranges sharing an OS page are locked and registered together.
The stream finishes reading before the host releases those pages.
The CPU also handles routing decisions, page faults and source
registration during decode. The staging counters report GPU bytes separately.

On November 24 a warm 8.44 MiB transfer took about 550 µs by CPU and
90–96 µs for the GPU kernel. That suggests roughly 55 ms per GiB available
before page faults, registration, synchronization and SSD reads. Merely
populating the source PTEs produced multi-second TP stalls at C8. Holding the
pages through copy completion removed those stalls in the repeated probe.
Both ranks copied all 5,615,861,760 decode staging bytes with the GPU across
the final loopback workload, including warmup and a two-turn tool call.
Those tests averaged 27 MiB of staged weights per 40-layer target pass;
the earlier live trace averaged about 1 GiB.

The targeted TP2 comparison used the 91.99 GiB seed placement on both
builds. The candidate also enabled the five-minute request window. Greedy
outputs matched for the 18 measured requests. At C1 the two 128-token
probes went from 48.8 and 42.6 to 45.6 and 42.8 engine decode tok/s. At C8
they went from 96.7 and 109.6 to 85.2 and 109.1 tok/s. Cold prefill took
2.03–2.04 s at C1 and 14.57–14.99 s at C8 across the two deployments. The
first measured C8 batch also read 2.50 GiB from the local disk on rank zero,
up from 1.18 GiB. These runs establish transfer offload and exact output on
the tested requests. They do not isolate residency policy from transfer cost
or establish a throughput gain on long-context agent traffic.

Both binaries came from working trees based on `f56957550a87`. Binary SHA-256
was `3fc122ceb8d1bf8759ecb9ca9e8ae8bcc5bdd6219c89bf1d3bfcb003b12e07f1`
for the fixed-placement CPU control and
`d2f9af01535e3cc18970baf9e076807e058ac2ec8ffd46934802993817b2d40a` for
the deployed build. Both ranks had zero process swap on the tested builds.

### Direct expert reads during prefill on two Sparks

With `DGPP_EXL3_DIRECT_PREFILL=1`, eight file workers per rank use
`O_DIRECT` to read the gate, up and down trellises of each demanded cold
expert from the prepared TP2 shards. The destination is the expert’s
existing GPU-visible scratch slot. The packer aligns the file header and
the prepared trellises support 4 KiB direct reads. The mapped prefill path
remains available with the switch off.

The GPU runs resident experts and the shared expert while the workers read.
Once a group of cold experts has all three projections available, the GPU
uses their staging slots directly. The row gather runs once per layer.
Each wave writes its original segment rows, and the ordered reduction runs
after the waves. A promoted expert moves from staging into its resident
slot after its current use. The prefill switch controls only prefill.

On November 25, the main thread on each rank spent 59–60% of a sampled
live prefill waiting for file pages. The predicted saving was up to that
share of the sampled interval if resident work covered the reads. A
targeted loopback comparison used four concurrent code-review prompts
of 29,056, 30,174, 31,012 and 50,484 tokens, prefix reuse disabled and
96 output tokens per request. Each build served two identical cohorts.

| C4 measurement | Mapped, runs 1 / 2 | Direct with ready groups, runs 1 / 2 |
|---|---:|---:|
| Cold prefill, engine seconds | 210.85 / 198.89 | 94.50 / 91.58 |
| Decode during engine steps, aggregate tok/s | 33.1 / 46.4 | 35.2 / 51.0 |
| Service wall time through all four completions, seconds | 222.38 / 207.12 | 105.35 / 99.08 |

All eight generated messages matched across builds. Both builds completed
the two-turn file-list tool check. Each rank had zero process swap and the
two ranks recorded identical operation streams within each boot. Both
binaries used working trees based on `f56957550a87`. SHA-256 was
`ca29fa3b4c9cdb82e790660c44281021a1b6be5da2b9ae3e3d7b713bddda44d9`
for the control and
`5480b11c7a61c7bb1a09981e4c0a8a576686d055e6a93ec95e7a64775afdd0cf`
for direct prefill.

Pooling the repeats gives 687 versus 1,513 computed prompt tokens/s.
During sampled prefill-only intervals of the second run, the control
incurred approximately 7,755 and 5,663 process major faults/s on ranks
zero and one. Both measured zero major faults/s with direct reads.
The candidate's decode kernel and mapped decode read path were unchanged.
Across the two candidate cohorts and the tool check, each rank staged
4,246 cold expert uses among 165,064 per-layer distinct expert selections
during decode. The GPU copied all 31.02 GiB staged per rank. This counter
includes file pages already present in memory. The decode path still
synchronizes to inspect route IDs and waits for mapped-page registration
and copy completion before launching the grouped expert computation.

These timings cover contexts through 50,484 tokens. The earlier live
requests ranged from 139,931 to 419,411 tokens.

### Graph replay and direct expert reads during TP2 decode

For the prepared TP2 shards, `DGPP_EXL3_PAGED_DECODE=1` enables target
graph replay within the eager scheduler. Keep `engine.decode_graph`
false. Set `DGPP_EXL3_DIRECT_PREFILL=1` to use the same rank-local
direct-read workers for prefill. Each worker reads a distinct expert's
three packed projections into its assigned GPU-visible slot.

After routing, the GPU tests the six original IDs per verification row
against the layer's residency mask. On a hit it continues directly to
expert execution. On a miss it publishes the IDs immediately. The host
starts the reads while the GPU executes the shared and resident experts.
As reads finish, the service stream executes ready groups using the
same sorted slots and equal-expert runs. It releases the graph for one
reduction in the original order. Gates, rotations, trellis arithmetic,
router weights and DSpark acceptance retain their EXL3 implementations.

The request-window policy sees the same route multiplicities and request
identities. The CPU accounts for completed layers while the graph advances.
Promotions from prefill or decode invalidate the affected layer's device
views and residency mask before its next target replay. Each rank logs
graph passes, wholly resident passes, layers that missed, and expert
triples and bytes read. An expert triple comprises three file extents.

The target graph uses the aggregate packed width, up to 96 rows at C16.
A prepared rank with all experts resident participates in the same TP
graph as a paging peer. Both ranks check their graph settings before
serving. A new shape can reuse a retired graph's TP slots. The eager
fallback also reads cold triples directly when the prepared extents are
available. The fallback still waits for the selected reads before running
the expert chain.

With `DGPP_DSV41_PAGED_DRAFT_GRAPH=1`, resident DSpark stages can replay
their first proposal block from the live token, position and slot arrays.
The EXL3 batched graph keys on the number of requests and their padded
accepted width. Static expert views are uploaded once per draft stage.
`DGPP_EXL3_BATCH_DRAFT_GRAPH=0` selects eager batched drafts for comparison.
To check a deployment, look for the request and row counts on each rank's
captured target and draft graphs. The local expert read totals can differ
between ranks when their placement differs.

The comparison predicted that removing the mapped copy alone would save
about 2 ms per target pass over the mixed workload. This estimate uses
the earlier 90–96 µs warm copy and roughly 23 cold expert triples per
pass. The graph also removes the per-layer route readback from resident
execution and overlaps demanded reads with GPU work on missed layers.
The November 25 graph-off and graph-on controls on the same build
(`9bce0c1cf096`, 430 target passes in the graph-on run) staged 80.066
and 80.051 decimal GB per rank. Both selected 10,011 cold triples. The
graph run executed 11,823 of 17,200 target layer calls with resident
weights throughout and issued direct reads on the other 5,377.

The final TP2 comparison used the same working-tree binary based on
`f56957550a87`, SHA-256
`2cdf1205bd5066768ae73c5d2e04abd985744a60355c6925e179f2c947fd2768`.
Both configurations used direct prefill, request-window residency and
the same 16 slots, prefix settings, DSpark depth and lookup allowance.
The selected configuration enabled paged EXL3 decode, batched draft
graphs and exact compact batched winners (`DGPP_DSV41_GPU_CANDIDATES=3`).
Each reported warm value is the arithmetic mean of two repeated cohorts
after the first exposure. All probes disabled prefix reuse. Rates count
generated tokens after the first token and charge only engine decode time.

| Concurrent requests | Mapped decode, tok/s | Selected decode, tok/s | Gain |
|---:|---:|---:|---:|
| 1 | 44.0 | 48.6 | 10% |
| 4 | 62.0 | 78.2 | 26% |
| 8 | 106.0 | 149.3 | 41% |
| 16 | 129.9 | 195.6 | 51% |

C1 and C4 used repository excerpts and 160 output tokens per request.
C8 and C16 used short coding prompts and 96 output tokens per request.
The first C8 cohort measured 65.0 and 125.3 tok/s and the first C16 cohort
99.1 and 182.5 tok/s. As requests finished, the engine averaged 6.08 and
11.69 live decode rows per step respectively. Both ranks captured the full
96-row, 16-request target and the 16-request neural draft. Across the
complete selected workload the bounded caches recycled three target and
97 draft variants.

A separate long C4 cohort computed 140,726 prompt tokens in 94.26 and
94.20 seconds. Decode took 14.83 and 8.56 seconds for the same 380
post-prefill tokens in 42 passes. Two earlier mapped control boots on these
prompts spent 10.58 and 10.86 seconds in decode. All 91 fixed-length
completions in the final comparison matched byte for byte. Both ranks had
zero process swap and matching operation streams within each deployment.

| Tool service wall time through the final answer | Mapped decode | Selected decode |
|---|---:|---:|
| One two-turn directory lookup | 3.65 s | 2.80 s |
| Four concurrent two-turn lookups over 3.3k–4.6k-token contexts | 24.16 s | 23.91 s |

All four concurrent calls used the correct directory and returned the
correct CSV filename. Recomputing both prompts took 21.71 of the 24.16
seconds on the control and 22.07 of the 23.91 seconds on the selected
configuration. The two short decode phases ran at 91 and 63 aggregate
tok/s on the control and 124 and 83 tok/s on the selected configuration.

The target graph and direct reads produced most of the measured gain.
On the intermediate build `b1a74c6d8284`, enabling exact compact
batched winners added about 1% on each warm C4 repeat with identical
outputs. The separate increment from capturing the batched draft was
within the observed variation. The largest individual prompt tested
here was 50,484 tokens.

### Sampled DSpark with concurrent tool-using agents

A tool grammar stays active throughout an agent request, including ordinary
reasoning. With mapped batch confidence enabled, a batch can shorten each
sampled slot's neural proposal during reasoning or ordinary
DeepSeek text before an optional tool call. Each rank sends its proposed
keep decision alongside the draft token picks in the existing collective.
Both ranks must agree to keep the optional row. The target still samples
each reached position with the request's RNG and grammar. Tool syntax and
JSON positions retain their existing draft policy. A single drafting slot
uses the scalar chooser. The batched rule applies from two drafting slots
through the engine's decode capacity. The startup log reports that capacity,
and shutdown reports optional proposals considered and dropped for every
batch size that used the rule.

On public traffic the five-proposal policy verified twelve target rows on
all 659 observed two-agent passes. In a separate 230-pass sample, proposals
four and five contributed 87 of 1,019 output tokens. A fixed depth of three
therefore needed to save about 12 ms from the observed 139 ms pass to break
even on the same positions. Adaptive depth can retain those proposals when
their estimated acceptance justifies the extra work.

Two captured prompts of 393,874 and 187,302 tokens rendered and tokenized
identically to their saved inputs. Each private TP2 boot attached the same
two prefix snapshots, warmed the 18 and 38 remaining tokens, then ran three
seed pairs at temperature 1 and top-p 1 with the original seven tool schemas.
The table uses scheduler engine-time deltas from intervals containing only
two-request decode steps. The service column sums wall time through both
responses for each of the three pairs, including their one-request tails.

| Batched draft policy | Engine C2 tok/s, by seed pair | Pooled C2 ms/pass | Service wall seconds, three pairs |
|---|---|---:|---:|
| Five proposals | 29.7 / 30.6 / 33.9 | 138.0 | 175.0 |
| Three proposals | 34.1 / 35.1 / 39.5 | 111.8 | 162.2 |
| Confidence, opening build | 38.0 / 39.7 / 43.8 | 104.4 | 151.6 |
| Confidence, repeat build | 37.9 / 39.5 / 43.6 | 104.4 | 151.9 |

All six output digests matched across the four boots. Five responses ended
in tool calls and one reached the 1,536-token test cap in each configuration.
The separate forced London and Paris tool calls returned the correct arguments.
The route traces for the long prompts showed 39.2 distinct target experts
per layer at five proposals and 28.3 under adaptive drafting. Mean demanded
expert payload fell from 49.8 to 42.1 MiB per two-request pass on each rank.
The two fixed-depth runs used binary `983da2771f56`. The adaptive opening
and repeat binaries were `3a7527ca3469` and `c180137c9627`, from changes
based on `d0554253`. Both ranks had zero process swap and matched operation
streams within each boot.

A separate pair of cold-start boots recomputed both full prompts before the
same test. Plain sampling returned 38.4 pooled C2 engine tok/s versus 32.2
with five proposals. Messages matched between those two boots. Recomputing
the prompts produced different continuations than restoring the saved KV,
so the plain result has a separate control.

#### Warm agent decode from C1 through C16

Sixteen distinct production prompts from two agent histories covered 100,483 to
393,874 tokens. The TP2 runs used the original seven tool schemas, identical
restored prefix lengths, temperature 1, top-p 1, and the same request seeds in
each build. One sweep ran in ascending concurrency with a 256-token output
limit. The second rotated prompt membership and seeds and ran in descending
order with a 384-token limit. Both allowed requests to finish early.

Engine throughput below counts intervals in which every decode step processed
the stated number of concurrent requests. Pooling both sweeps by engine time
excludes prefill and the portions of a batch after an agent finished. These are
warm agent replays. The control binary was
`983da2771f562ab62738426e2f1b7bdfef8dfdf1fbed5685b20b70022c51a22f`
and the adaptive binary was
`bf70cf3eb2f710ab307784489540064b1fe49466fd15977815e3a9f0306ff536`,
built on `d0554253` with serving patch SHA-256 `2c61073e862050bbebaa5ef0c0225927d81f2824fae0ee66f0ea0dd52c9f5b0b`.

| Active requests | Control tok/s | Adaptive tok/s | Change | Control ms/pass | Adaptive ms/pass |
|---:|---:|---:|---:|---:|---:|
| 1 | 30.56 | 30.80 | +0.8% | 70.4 | 69.8 |
| 2 | 40.09 | 48.60 | +21.2% | 128.0 | 102.8 |
| 3 | 53.24 | 61.78 | +16.0% | 187.4 | 154.8 |
| 4 | 47.88 | 58.84 | +22.9% | 220.9 | 175.1 |
| 5 | 42.07 | 54.61 | +29.8% | 255.9 | 191.9 |
| 6 | 52.76 | 64.84 | +22.9% | 290.7 | 232.5 |
| 7 | 48.38 | 61.49 | +27.1% | 325.9 | 249.5 |
| 8 | 52.35 | 64.20 | +22.6% | 360.1 | 280.8 |
| 9 | 53.26 | 67.64 | +27.0% | 392.7 | 298.2 |
| 10 | 54.55 | 69.80 | +28.0% | 420.1 | 319.3 |
| 11 | 51.54 | 73.86 | +43.3% | 525.5 | 355.5 |
| 12 | 55.80 | 77.29 | +38.5% | 539.9 | 378.3 |
| 13 | 47.41 | 71.15 | +50.1% | 564.0 | 364.4 |
| 14 | 54.10 | 76.29 | +41.0% | 602.9 | 412.4 |
| 15 | 55.00 | 77.61 | +41.1% | 637.9 | 440.3 |
| 16 | 57.13 | 76.09 | +33.2% | 649.9 | 472.7 |

Both seed sets gained engine throughput and finished sooner at each width from
C2 through C16. C1 used the scalar path in both builds. Across all 32 batches,
total service time through the final responses, including warm prefix handling
and the lower-concurrency tails, fell from 1,682.4 to 1,341.6 seconds (20.3%).
All 272 response digests matched. In both builds, 61 responses ended with a
tool call and 211 reached their output limit. This measures the time through
those limits. The short sweeps do not establish arbitrary agent task completion
times or cold-prefill performance.

Both ranks reported identical keep/drop counts at every actual drafting width
from 2 to 16 and matched operation streams on shutdown. Their route traces
also agreed on the number of target rows per full-width pass. At C8 the mean
fell from 48.0 to 30.4 rows. At C16 it fell from 96.0 to 60.0, and rank 0's
demanded expert reads fell from 46.8 to 37.2 per pass. Each build returned
the expected function and arguments on 133 additional forced tool calls
spread over C3–C16. No requests were suspended and both serving processes
reported zero swap. The selected policy uses adaptive depth during free text
at every batched width tested.

## The numerics

A product with an EXL3 matrix is `svh ∘ H_N (H_K (x ∘ suh) · W_inner)`
with 128-point Hadamard rotations over √128 on both axes and `W_inner`
the codebook values. The engine's chain: the bf16 activation row is scaled
by `suh` and rotated in fp32, scaled, and rounded to fp16 — the one
rounding the format adds — then multiplied by the fp16 codebook values on
the tensor cores with fp32 accumulation in ascending k; the outputs are
rotated and scaled by `svh` in fp32 and rounded once at the site (bf16 or
f32). The row's chain does not depend on how many rows ride in a launch
(1 to 128 rows take one weight stream — the 128-row A tile since
2026-10-23; larger prompts run 128-row groups with the same chain), so
the batch family's row invariance holds here as for the other formats. The numpy reference (`tools/dsv41_reference_dump.py`)
decodes the trellis independently and models the same single fp16
rounding; the forward chain on the EXL3 fixture passes the strict
teacher-forced budgets of the release fixture (every layer's streams
within 0.6 % relative l2, the kept rows' top-1 exact, the DSpark rows
within 1 %).

Tensor parallelism slices every matrix on whole 128-blocks of the rotated
axis: at world 4 the experts' intermediate of 2,304 (18 blocks) splits
640 / 640 / 512 / 512 on even-indexed experts and 512 / 512 / 640 / 640
on odd ones (the shared expert by its layer's parity), so a step's expert
bytes even out across the ranks; the head's 129,280 rows 253 / 253 / 252
/ 252 blocks, the attention's query heads and output groups as the
release's.
World 4 is the deployment that fits: the template's memory plan reads
81.8 GiB on rank 0 at sixteen slots (the resident weights with the
replicated embedding, the 14 GiB prefix arena and the 1M-token pool;
81.5 GiB at twelve slots, 87.5 at six before the expert slices were
balanced across the ranks on 2026-10-23), against ~116 GiB free per node.

## Serving

Four DGX Spark nodes, tensor parallel, the 1017 template's shape
([deploy/cluster_deepseek-v4.1-flash-1017_exl3-3.5bpw_w4.example.json](../../deploy/cluster_deepseek-v4.1-flash-1017_exl3-3.5bpw_w4.example.json)):
sixteen request slots at DSpark depth 5 — the block's five drafts, the
confidence-scheduled verify depth choosing among 1, 3 and 5 of them a
step (depth 4 until the evening of 2026-10-23: the fifth draft pays on
code, tables, JSON and counting, where the head's survivals stay high
through the block) — (the family's decode batch is 96 rows since the evening of
2026-10-23 — 64 and twelve slots that morning, 32 and six slots before:
the aggregate past six streams is where the pack trailed most), the
bounded prefill with a 4,096-token first chunk for a
lone prompt (`engine.prefill_initial_tokens`), the full 1M-token context,
the indexer budget at the checkpoint's 512, and `engine.engram_source:
"deepseek-ai/DeepSeek-V4.1-Flash-1017"` — that repository must be in every
node's model cache (its 48 shards; only shards 47 and 48 are read).

The pack is lossy against the release (3.5 bits per weight on average
against the release's MXFP4 experts and FP8 dense stack); on the
task-level evaluations (`scripts/serve_eval.py`) it is indistinguishable
from the release — the campaign below reads HumanEval 159/164, GSM8K
293/300 (294 in the morning's six-slot run), schema extraction 100/100
against the release's 157 / 295 / 100.

### Rank-local SSD experts on two Sparks

A TP2 rank owns 110.74 GiB of routed target trellis codes. To put a
bounded part of that payload in device allocations, prepare a snapshot on
each rank's local SSD. Pass the same source revision and demand trace to
both runs. Set `RANK` to 0 on the head and 1 on the peer.

```sh
python3 scripts/pack_exl3_tp2.py "$SOURCE" "$LOCAL_SNAPSHOT" "$RANK" \
    --routes "$DEMAND_TRACE" --resident-gib 89
```

The budget covers the codes of the selected target experts. Scales,
dense weights, draft weights, KV and runtime memory have separate
allocations. Placement ranks experts by layer-call touches per byte in
the trace. The snapshot records each expert's original bit width and
contains only the rank's intermediate slice in the projection kernel's
tile order.

With mapped TP2 decode transfers, the loader keeps the remaining target codes
mapped from the local SSD. A layer containing cold experts collects its
router IDs, then copies each distinct cold expert selected by the batch
once into a reusable pinned buffer. The expert kernels read it directly
on GB10. A fully resident layer skips that synchronization and copy.
The buffer is sized for the widest layer's cold trellises. Linux can
retain recently read expert pages in the filesystem cache. A staged
expert therefore does not necessarily cause a physical disk read.

Set `engine.decode_graph` to false for this path. GPU demand faults from
the file mappings caused collective timeouts in two-rank serving. Register the local
snapshot under the model ID on each rank and set `engine.engram_source`
to the local Engram provider. Its checkpoint configuration determines
the table format. Leave `engine.expert_streaming` unset for this layout.
If the placement file is absent, every target expert uses the cold tier.

## Measured (2026-10-24, four nodes): the campaign of record

The full row set of [benchmarks](../benchmarks.md) on source `b423d5db` plus the day's working tree, binary
`9a179b15a6de02fa`, the sixteen-slot template with the five-draft DSpark block, in one `serve_campaign.py run`
with the five DSpark mode boots (2026-10-24 00:06–00:54 UTC; every rank at zero swap before and after, zero cached
tokens in the 12 cold probes, matching operation streams in 7/7 launches, the plain boot's transcripts identical
to the default's in 5/5 classes, 9/9 API checks, isolation identical). The middle column is the previous day's
campaign on the twelve-slot template with the expert-run slot form (binary `6f8bccfa5b70efef`, 12:56–13:45 UTC,
the same gates); the last is the release's MXFP4/FP8 template on the same shape (six slots, DSpark depth 4
scheduled, the 1M context), its campaign of 2026-10-20 (`283a52f7`, binary `f4e9e9cdb16acf86`). Two more
campaigns of 2026-10-23 are quoted in the text where they separate the steps: the six-slot template at 05:41 UTC
(binary `c7efb833f88a06e3`: C1 67.0 / 91.5 / 105.0 / 93.1 / 65.0 tok/s by class, C8 91.1–137.9) and the
sixteen-slot template at depth 4 on this same binary at 19:26 UTC (C1 71.0 / 91.6 / 121.5 / 112.1 / 71.5, C8
165.3–242.4).

| | EXL3 3.5bpw, sixteen slots, five drafts (`9a179b15a6de02fa`) | EXL3 3.5bpw, twelve slots, run form (`6f8bccfa5b70efef`) | MXFP4/FP8 release, 2026-10-20 (`283a52f7`) |
|---|---|---|---|
| C1 decode tok/s (prose / code / JSON / math / chat) | 70.7 / 92.0 / 134.2 / 111.4 / 70.1 | 70.6 / 96.2 / 119.3 / 111.3 / 70.9 | 53.5 / 80.0 / 89.4 / 87.5 / 55.0 |
| Decode tok/s by concurrency, C1 / C2 / C4 / C8 | 70.1–134.2 / 95.7–182.4 / 127.8–206.6 / 165.0–247.7 | 70.6–119.3 / 96.7–170.3 / 126.4–183.7 / 167.7–224.0 | 53.5–89.4 / 75.5–121.9 / 94.7–130.3 / 83.8–139.0 |
| Wall tok/s, C1 / C2 / C4 / C8 | 67.6–124.3 / 92.9–170.4 / 124.3–195.6 / 160.3–235.8 | 68.1–111.1 / 93.5–159.5 / 122.8–174.7 / 162.7–214.1 | 52.0–84.6 / 73.4–115.8 / 92.2–125.2 / 81.7–132.7 |
| Cold prefill s, 2K / 8K / 32K | 1.188 / 3.446 / 13.331 | 1.166 / 3.398 / 13.326 | 1.006 / 2.638 / 10.024 |
| Context decode ms per pass (tok/s), short / 32K / 64K / 128K / 256K / 512K | 34.70 (91.2) / 37.80 (95.0) / 38.14 (85.7) / 40.67 (81.4) / 44.39 (74.6) / 52.38 (65.8) | 33.18 (94.3) / 35.59 (93.0) / 37.37 (85.3) / 38.78 (78.3) / 42.81 (77.4) / 50.58 (59.3) | 43.12 (73.0) / 44.82 (72.9) / 45.64 (69.5) / 48.49 (64.9) / 51.99 (53.3) / 60.35 (51.5) |
| Context prefill s, short / 32K / 64K / 128K / 256K / 512K | 0.272 / 12.470 / 25.652 / 54.885 / 125.507 / 345.781 | 0.260 / 12.516 / 25.622 / 54.724 / 125.425 / 345.913 | 0.263 / 9.684 / 19.999 / 43.577 / 103.139 / 301.219 |
| Decode modes, C1 tok/s: plain / DSpark 1 / 2 / 3 / 5 / adaptive | 52.6–53.0 / 65.0–76.6 / 69.2–99.3 / 67.0–110.9 / 58.3–135.1 / 70.1–134.2 (≤5) | 52.9–53.1 / 65.0–75.9 / 71.2–100.6 / 66.8–107.6 / 57.2–129.8 / 70.6–119.3 (≤4) | 41.7–41.9 / 50.2–59.5 / 50.1–76.5 / 47.8–82.6 / 39.6–96.7 / 53.5–89.4 (≤4) |
| HumanEval / GSM8K / extraction | 160/164 / 295/300 / 100/100 | 159/164 / 293/300 / 100/100 | 157/164 / 295/300 / 100/100 |

What the second day's two programs bought between the twelve-slot and the sixteen-slot columns. The decode batch
96 rows and sixteen slots (the multi-row program of 2026-10-23 evening, [plan §3.6](../deepseek_v41_flash_exl3_plan.md)):
the C8 cell is eight live streams on a sixteen-slot world — its step at 40 rows 91 → 82.5 ms on the counting
prompt — and sixteen identical streams decode at 128 ms a step where the twelve-slot template queued four. The
five-draft block under the schedule's three options (1, 3, 5), on the same binary as the depth-4 sixteen-slot
campaign: JSON 121.5 → 134.2 tok/s at C1 (4.25 → 5.10 tokens a step), the C2 / C4 / C8 tops 174.9 → 182.4 /
195.0 → 206.6 / 242.4 → 247.7, prose 71.0 → 70.7, code 91.6 → 92.0, math 112.1 → 111.4 and chat 71.5 → 70.1
(all four within the three-repeat spread; the prose and chat passes are the same 29–31 ms at four or five drafts,
the schedule holding them at one to three rows). Against the twelve-slot column: C1 JSON +12 %, code −4 % (its
transcript drafts 3.19 tokens a step here against 3.04 at depth 4 and 96.2 tok/s on the twelve-slot world's
shorter step), prose, math and chat level; C2 +7 %, C4 +12 % and C8 +11 % at the top.

What the first day's levers bought, cell by cell between the six-slot and the twelve-slot campaigns. The C8 cell took two steps:
twelve slots made it eight live streams instead of six live and two queued (prose 91.1 → 136.8, code 131.3
→ 158.5, JSON 137.9 → 174.8, math 119.3 → 162.2, chat 96.0 → 148.2 tok/s on binary `dde85abfaa953cc1`), and
the expert-run slot form then took it to 167.7 / 200.8 / 224.0 / 208.3 / 177.9 (the step 71.6–128.3 ms for
12.0–28.7 tokens): an expert several rows pick is now streamed and trellis-decoded once a step instead of
once a slot. The same form is the C1 gain — prose 67.0 → 70.6, code 91.5 → 96.2, JSON 105.0 → 119.3, math
93.1 → 111.3, chat 65.0 → 70.9 (the pass 27.8–35.6 ms at 1.96–4.25 tokens; the twelve-slot campaign before
the form read 66.4 / 89.0 / 110.0 / 101.6 / 66.4): the shared expert's five-row run and the draft block's own
duplicate picks. C2 +6–20 % and C4 +9–25 % by class follow. The plain one-row pass 20.0 → 18.9 ms (the deep
slot ring, the balanced slices, the fused reduce's launches gone); the context matrix 2–8 % less a pass from
a short prompt to 512K. Prefill 1.225 / 3.489 / 13.607 → 1.166 / 3.398 / 13.326 s (−5 / −3 / −2 %: the
4,096-token first chunk at 2K, the 128-row dense tile at 8K and 32K), the 512K prompt 350.7 → 345.9.

Against the release: the plain pass 18.9 ms against 23.9 (+27 % tok/s), and the drafted cells follow it —
C1 +20 % (code) to +33 % (JSON) by class, C2 +28–40 %, C4 +33–41 %, the context matrix 16–23 % less a pass
from a short prompt to 512K; the C8 cell 167.7–224.0 against 83.8–139.0 is twelve slots against six (the
release's C8 is six live and two queued, with that cell's three-repeat spread measured in the release's card,
"The six-slot template at C6 and C8").

Quality: 159/164, 293/300, 100/100 against the release's 157/164, 295/300, 100/100 and the morning's 159 /
294 / 100 — within the sets' repeat noise (the release's own two campaigns read 157 / 295 and 157 / 294). The
3.5 bpw trellis costs nothing these three tasks measure. Six responses hit the 2,048-token cap (five
HumanEval, one GSM8K); at the 8,192 retry the five HumanEval items completed and passed, the GSM8K item
completed and failed.

Prefill is the column the release keeps: 1.166 / 3.398 / 13.326 s against 1.006 / 2.638 / 10.024 (+16 / +29 /
+33 %), the 512K prompt 345.9 s against 301.2 (+15 %); per token ~1,730 / 2,340 / 2,400 tok/s at 2K / 8K /
32K. Of the plan's second prefill round ([§3.4](../deepseek_v41_flash_exl3_plan.md)) the 128-row A tile
landed this day; the deeper B ring and the reconstruct-to-fp16 tensor-core form for the large dense chunks
remain open, with the short-prompt floor (0.52 ms a token at 3K against 0.42 at 47K: the per-walk costs of
the folds, the Engram gather, the row copies and the attention over a short ring).

The decode modes: fixed depth 5 wins JSON and math (135.1 / 118.0 against the schedule's 134.2 / 111.4) and
loses code, prose and chat (88.3 / 58.3 / 65.8 against 92.0 / 70.7 / 70.1); the schedule takes 70.1–134.2
without a per-class choice. Its constants are the pack's own pass costs since 2026-10-23 evening
(`engine.mtp_schedule_base_ms` 19.9, `engine.mtp_schedule_row_ms` 2.95, from the mode boots' curve) with three
depth options (`engine.mtp_schedule_options` 3: 1, 3 and 5 of the five drafts).

Before the morning's run, the first requests on the pack exposed a decode-graph defect, fixed before any row
was taken (the plan's §7 has the record): `GlmMoeLayer::prepare_graph_table` wrote the routed EXL3 expert
views into the graph's per-slot table but had shared-expert branches for the NVFP4 and packed-int forms only,
so every graph step ran each MoE layer's shared expert on a stale view — the first token after a prefill
right, the text degrading within a few tokens, the eager engine right. The MoE test's EXL3 decode case now
runs the graph table (bitwise the host chain) and the engine test's exact graph-vs-eager comparisons stand.

## License and attribution

The EXL3 format, its `mul1` codebook and the decoding procedure follow
exllamav3 (MIT, Turboderp; [docs/licenses/exllamav3.md](../licenses/exllamav3.md)).
The engine's kernels, loader and reference are DGPP's own implementations
of that contract. The weights are the re-pack's authors' redistribution of
DeepSeek's release under the terms stated in the pack's repository.
