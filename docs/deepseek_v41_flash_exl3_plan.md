# DeepSeek-V4.1-Flash-1017 in EXL3 3.5 bpw — port plan and record (2026-10-22)

Status: in progress. The checkpoint census, the format contract and the
numerics contract below come from the repository's headers (44 shards read
over HTTP range requests, 192,495 tensors, 239.95 GiB), its `config.json`,
`exl3_k_map.json` and model card, and from the exllamav3 sources at the
quantizer's revision (`ba2feb2`, the dev branch the card names); the
decoder was checked on real tensors of this pack against the base
checkpoint before any engine code was written (§2.4). Numbers that are
not measured on the fabric say so.

References: <https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-3.5bpw>
(revision `04a492fc3b4d25ddbab8f2d2f07f235ec77c9010`),
<https://github.com/turboderp-org/exllamav3> (MIT; the codebook, the
trellis packing and the Hadamard conventions are its), the base model
<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017> (the Engram
tables, see §1.3), [deepseek_v41_flash_plan.md](deepseek_v41_flash_plan.md)
(the family's architecture and the MXFP4/FP8 deployment this one extends).

## 0. Summary

The pack is the 1017 release re-quantized by exllamav3's trellis
quantizer: **every projection, expert, head and draft matrix is an EXL3
matrix** (`trellis` int16 + `suh`/`svh` fp16 + the `mul1` codebook marker);
routers, norms, mHC coefficients, the embedding, the attention sinks and
the DSpark Markov/confidence heads keep native widths (some re-stored in
F16/F32, §1.2); the vision tower is BF16 and skipped as before. The two
Engram tables are **not in the pack**: they are the base repo's shards
47/48, already resident on every node of the fabric.

Bit widths (the card's recipe, confirmed from the trellis widths): routed
experts 4 bits on layers 0–9 and 30–39, 3 bits on 10–29; the shared
experts, every attention projection, the compressors, the indexer `wq_b`,
the Engram `wkv`, the head, `main_proj` and all three DSpark layers 6 bits;
the indexer `wk` 8 bits. 3.53 bits per weight over the trunk.

What the port is: a fifth weight format on the shared cores — the
**trellis-decoded fp16 B fragment** fed to `mma.sync` with fp16 A
fragments, where A is the activation row rotated by the format's 128-wide
Hadamard and scaled by `suh`, and the output is rotated back and scaled by
`svh` (§2.2). Decode GEMV, MoE slot kernels, grouped prefill GEMM and the
head all follow that one chain; the loader re-tiles the trellis so a warp
streams one output tile's k range contiguously (§3). Serving is a world-4
deployment: ~61 GiB of weights per rank (the card: 121.5 at world 2, which
does not fit a Spark).

What the port is NOT: a dequantize-at-load path. The EXL3 weight is not
representable in bf16 or fp8 (a codebook value is an fp16 number and the
effective weight is a 128-point Hadamard mix of 128 of them), so any
resident re-encoding would be a second quantization. The engine runs the
checkpoint's own chain, the one exllamav3 runs — the family rule of
[native-checkpoint recipes](adding_a_model.md#4-engine-keys-exact-defaults).

## 1. Checkpoint census

### 1.1 The EXL3 matrices

Every quantized matrix `X` is four tensors:

| tensor | dtype | shape | meaning |
|---|---|---|---|
| `X.trellis` | I16 | `[K/16, N/16, 16·bits]` | the packed trellis states, one 16x16 tile per `[kt, nt]` (K = the matrix's input width, N its output width — the HF weight is `[N, K]`) |
| `X.suh` | F16 | `[K]` | the input-side per-channel factor (real values in this pack: the quantizer's refitted input scales, ≈ ±0.03 on `wq_a`) |
| `X.svh` | F16 | `[N]` | the output-side per-channel factor (real values in [−1.06, 1.06]: `out_scales: always`) |
| `X.mul1` | I32 | `[]` | the codebook marker, `-2082680531` = `0x83DCD12D` |

`bits = trellis.shape[2] / 16`. Every K and N of the pack is a multiple of
128 (the Hadamard block), which the loader checks.

| group | tensors | K x N | bits | per-rank placement at world 4 (§3.1) |
|---|---|---|---|---|
| attention `wq_a` | 40 + 3 draft | 5120 x 1280 | 6 | replicated |
| attention `wkv` | 40 + 3 | 5120 x 512 | 6 | replicated |
| attention `wq_b` | 40 + 3 | 1280 x 32768 | 6 | N sliced by heads: 16 heads x 512 = 8192 |
| attention `wo_a.slice.0..7` | 320 + 24 | 4096 x 1024 each | 6 | two whole slices (the rank's groups) |
| attention `wo_b` | 40 + 3 | 8192 x 5120 | 6 | K sliced by groups: 2048 |
| indexer `wq_b` | 8 index sources | 1280 x 4096 | 6 | replicated |
| indexer `wk` | 4 kv sources | 512 x 128 | 8 | replicated |
| compressor `wkv` / `wgate` | 4 / 3 | 5120 x 512 | 6 | replicated |
| Engram `wkv` | 2 | 6144 x 25600 | 6 | K sliced by hash heads: 3 ranges of 512 |
| routed experts `w1`/`w3` | 15,360 each | 5120 x 2304 | 4 / 3 | N sliced on the intermediate: 640/640/512/512 on even experts, 512/512/640/640 on odd (§2.3) |
| routed experts `w2` | 15,360 | 2304 x 5120 | 4 / 3 | K sliced the same way |
| shared experts `w1`/`w3`/`w2` | 40 each | as the routed, 2304 wide | 6 | as the routed, by the layer's parity |
| draft experts (`mtp.*`, 128 per stage) | 384 each | as the routed | 6 | as the routed |
| `main_proj` | 1 | 15360 x 5120 | 6 | replicated |
| `head` | 1 | 5120 x 129280 | 6 | N sliced on 128-row blocks: 32384/32384/32256/32256 |

Bytes: the routed experts 221.5 GiB (3 x 73.8), the draft experts 9.5, the
dense attention stack 3.5, the shared experts 1.0, the head 0.46, the
embedding 1.23 (BF16), everything else under 1 GiB. Per rank at world 4,
before the memory plan runs: ≈ 61 GiB.

### 1.2 Native tensors whose dtype changed

The pack stores some native tensors in widths the base checkpoint did not
use. The loader takes them only when the conversion is exact, and refuses
the checkpoint otherwise (a check, not a silent cast):

| tensor | base | pack | loaded as |
|---|---|---|---|
| `ffn.gate.weight` (routers, trunk and draft) | BF16 | F16 | bf16 — exact iff every value is bf16-representable (checked at load) |
| `ffn.gate.bias` | F32 | F16 | f32 (the F16 value, exactly) |
| `indexer.weights_proj.weight` | BF16 | F16 | bf16, checked |
| `engram.q_weight` / `k_weight` | BF16 | F32 | bf16, checked (equal to the base's bf16) |
| `mtp.2.markov_head.head.weight` | BF16 | F16 | bf16, checked |
| `mtp.2.confidence_head.proj.weight` | BF16 | F16 | f32 (exact; the engine keeps it f32 already) |
| `ffn.gate.bias_vl` | F32 | F32 | never loaded (image tokens) |

The F16 copies are the pack's values, not the base's: an F16 cannot hold a
bf16 below 2^-24, so the routers' and `weights_proj`'s smallest entries
(0.01 % of them, |w| < 3e-8) were flushed or rounded when the pack was
written (relative RMS 6e-9 against the base), and the router bias is the
base's F32 rounded to F16 (relative 4e-4 at most). The checked bf16
conversion is lossless on the pack; the deployment's routing is the
pack's, as exllamav3's is. Everything else (norms BF16, `attn_sink` F32,
`hc_*` F32, `embed` BF16, `markov_head.embed` BF16, vision BF16) is as in
the base release.

### 1.3 The Engram tables

`layers.1.engram.embed.{weight,scale}` and `layers.14.engram.embed.*` are
absent from the pack; the card names the base repo's shards
`model-00047-of-00048.safetensors` (sha256 `76a05106…`) and
`model-00048-of-00048.safetensors` (`9dc51433…`) as their source, which
the fabric holds under the base snapshot on every node. The deployment
names that snapshot (§6: `engine.engram_source`), the loader maps the
tables from it, and the Engram sidecar (`dgpp_engram_tables.json`, the
tokenizer's hash constants) is the base snapshot's — the pack ships the
same `tokenizer.json`.

## 2. The format and numerics contract

### 2.1 The trellis code

Per 16x16 tile, 256 weights in the mma fragment order (`tensor_core_perm`:
position `8t + j` of lane `t` is tile element `(r, c)` with
`r = (t % 4)·2 + {0, 1, 8, 9}[j % 4]`, `c = t / 4 + 8·(j / 4)` — `r` along K,
`c` along N). The tile's `16·bits` int16 words, read as little-endian
uint32 words, form a 256·bits-bit stream MSB-first; position `p`'s 16-bit
state is the stream's bits `[(p+1)·bits − 16, (p+1)·bits)` modulo
256·bits (a tail-biting ring: position 0's high bits are the stream's
last `16 − bits` bits); the low `bits` bits of that window are position
`p`'s own. The codebook value of a state `s` (the `mul1` codebook) is

    x = (s · 0x83DCD12D) mod 2^32
    h = 1024 + (byte sum of x)              — an fp16 bit pattern in [0x6400, 0x67FF]
    value = fp16( fp16(h) · 0x1eee + 0xc931 ) — an hfma: 1/147.7 and −10.39, fp16-exact

i.e. 1,024 distinct fp16 values in about [−3.46, 3.47]; the kernel computes
it as imul + dp4a + hfma, no table (exllamav3 `codebook.cuh`,
`decode_3inst<2>`).

### 2.2 The weight and the forward

With `w_inner[k, n]` the decoded tile values (K x N, the "rotated basis"),
`H` the 128-point Sylvester Hadamard divided by √128, applied blockwise:

    W[k, n] = suh[k] · (H · w_inner)[k, n] … then · H on n … · svh[n]
    W = D_suh · H_K · w_inner · H_N · D_svh ;  the HF weight is W^T

and the forward of a row `x` (1 x K) is

    xh = (x ∘ suh) · H_K           (blockwise over 128-k blocks)
    y_inner = xh · w_inner          (the GEMM on the decoded values)
    y = (y_inner · H_N) ∘ svh      (blockwise over 128-n blocks)

exllamav3 computes exactly this (`had_r_128` with `suh` as the pre-scale
before the GEMM, with `svh` as the post-scale after; `exl3_gemm` /
`exl3_gemv` on the trellis). The arithmetic it uses, which this port
takes as the reference chain (`hadamard_inner.cuh`, `exl3_gemm_inner.cuh`):

1. input: the row in fp16, multiplied by `suh` **in fp16**
   (`__hmul2`), then the 128-point butterfly **in fp32** (the four-element
   stage in registers, the 32-lane stages by shuffles), the result times
   `1/√128` (`0.088388347648f`) rounded **to fp16** once;
2. the GEMM: `mma.sync.m16n8k16` with fp16 A (the row above) and fp16 B
   (the codebook values, exact), **fp32 accumulation** in ascending k
   (sm_86 alone accumulates in fp16; the GB10 does not);
3. output: the fp32 accumulators through the same fp32 butterfly, times
   `1/√128`, then times `svh` **in fp32** (the fp32-output form; the fp16
   form rounds to fp16 first and multiplies by `svh` in fp16).

The engine's chain, fixed here:

- the activation row arrives as bf16 (the residual stream); it is widened
  to fp32, multiplied by `suh` in fp32 (exact: an fp16 times a bf16 fits
  fp32), rotated in fp32, scaled by `1/√128` and rounded to fp16 once —
  the same operations as the reference's fp16 input path up to the first
  multiply, which the reference performs in fp16 (a rounding this chain
  does not take);
- the mma in fp16 x fp16 with fp32 accumulation, ascending k, the same
  chain whatever the row count (the row-count invariance every decode
  format here keeps);
- the output rotation in fp32, `1/√128`, `svh` in fp32 (the reference's
  fp32-output form), then the site's own rounding: bf16 where the stream is
  bf16, fp32 where the consumer takes fp32 (the MoE down partials, the
  logits).

So the engine's chain is the reference's fp32-output chain with one fewer
rounding at the input; it is not bitwise exllamav3 (a different fp32
accumulation order inside the mma tiles, as every GEMM here is to its
reference). The task evals and the perplexity gates judge it, as for the
other quantized families; the port's own gates are the kernel-vs-host-oracle
parity tests (§5).

Why fp16 and not bf16 on the tensor cores: a codebook value has 11
significant bits; rounding it to bf16 would be a second quantization of
every weight (relative 2^-9 per value, uncorrelated), which the lossless
rule forbids for a weight-format path. The fp16 mma runs at the bf16
mma's rate on the GB10.

Where fp16 activations could overflow: the rotated row is the bf16 row
scaled by √128 at most per element and typically ≈ 1x in magnitude
(the Hadamard preserves the 2-norm; `1/√128` normalizes it). The sites
that feed EXL3 matrices are post-norm rows (attention input, the q/kv
latents, the indexer and compressor inputs, the expert inputs, the SwiGLU
outputs clamped at 10, the attention output, the draft's concatenated
states). fp16's range (65,504) is not reached by any of them in the
reference, which runs the whole model in fp16; the kernels saturate on
conversion rather than produce inf, and the host oracle test covers the
large-magnitude rows.

### 2.3 TP slices and the 128 blocks

The forward's two rotations act on 128-element blocks of K and of N
independently, so a TP slice must hold whole blocks on its sliced axis
(an output block mixes 128 consecutive pre-rotation columns; an input
block mixes 128 consecutive activation elements):

- output-sliced (`wq_b` by heads, the experts' `w1`/`w3`, the head): the
  rank's N range is whole 128-blocks; `svh` is sliced with it;
- input-sliced (`wo_b` by groups, the experts' `w2`, the Engram `wkv` by
  hash heads): the rank's K range is whole blocks; `suh` is sliced with
  it; the rank's partial output goes through the output rotation and
  `svh` before the cross-rank sum (the rotation is linear, so the sum of
  the rotated partials is the rotated sum; each rank rotates its own
  partial and the FFN all-reduce stays a plain sum).

The attention sites divide (16 heads x 512, 2 groups x 1024/4096). The
experts' intermediate 2304 = 18 blocks does not divide by 4: **the
intermediate is sliced 5/5/4/4 blocks (640/640/512/512) on even-indexed
experts and 4/4/5/5 on odd ones** (`exl3_expert_block_split`, 2026-10-23;
a layer's shared expert takes the layer's parity) — a rank's `w1`/`w3`
carry 640 or 512 rows per expert and its `w2` the matching columns; the
collective shape (H-wide partials) does not depend on the slice width,
and the slot and grouped kernels take each expert's width from its view.
With one rule for every expert the busiest rank carried 11 % more expert
bytes than an even split (640 against 576) and the step waited for it at
every fold; alternating the remainder between the halves of the world
puts a decode row's six experts at 27.7 blocks on the busiest rank in
expectation (30 before, 27 even), and a 14-row step at 9 % fewer. The
resident buffers take the widest slice (640 on every rank). The head's
129,280 rows (1,010 blocks) split 253/253/252/252 blocks; the vocabulary
range per rank is journaled as before.

### 2.4 The decoder checked on the pack (2026-10-22)

A numpy decoder written to the rules of §2.1–2.2 (the one that reviewed
the Qwen3.8 EXL3 pack on 2026-09-30, memory `exl3-qwen38-review`) was
run on tensors fetched from this pack and compared with the base
checkpoint's own values — the check that the bit order, the permutation,
the codebook and the two rotations are the pack's and not a plausible
variant (a wrong one lands near relative RMS 1.4):

| tensor | bits | relative RMS vs the base matrix | max abs / max |base| |
|---|---|---|---|
| `layers.0.attn.wq_a` (base: fp8 e4m3 + e8m0/32x32) | 6 | 0.0203 | 0.044 |
| `layers.0.ffn.experts.0.w1` (base: MXFP4) | 4 | 0.0794 | 0.095 |
| `layers.10.ffn.experts.0.w2` (base: MXFP4) | 3 | 0.1371 | 0.148 |

The classes measured on the Qwen3.8 EXL3 pack against its BF16 base were
0.137–0.142 at 3 bits and 0.036–0.041 at 5 bits; the 4- and 6-bit values
here sit where the rate–distortion constant of that study
(relative RMS x 2^bits ≈ 1.2) puts them. The `mul1` marker is
`0x83DCD12D`; `suh` and `svh` are both real per-channel vectors (640 and
298 distinct values on `wq_a`), applied as §2.2 says whatever their values.

## 3. Resident layout and kernels

### 3.1 The resident matrix (`Exl3Matrix`, `models/exl3_matrix.hpp`)

    tiles  uint8 [N/16][K/16][32·bits]   the trellis re-tiled n-tile-major: an output tile's k range contiguous
    suh    f16   [K]                     this rank's K slice
    svh    f16   [N]                     this rank's N slice
    rows N, cols K, bits (3..8)

A lossless re-ordering of the checkpoint's tile bytes (the tile contents
are untouched); the loader slices n-tiles for an output slice and k-tiles
for an input slice. K and N multiples of 128; the n-tile-major stream of
one output tile is `K/16 · 32·bits` bytes (wq_b: 320 tiles x 192 B).

### 3.2 The decode core (`kernels/exl3_gemv.cu`)

One kernel family for m ≤ 64 activation rows (the decode batch) and the
prefill's 64-row groups, built on the streaming GEMV's shape
(`mma_gemv.cu`): a block of eight warps owns 128 outputs (eight n-tiles,
one per warp) and walks the k range in 128-k windows:

- A: the block stages the window's activation rows once (bf16 from the
  caller's buffer), rotates each row's 128 elements by `suh` and the
  Hadamard in fp32 and stores fp16 to shared memory; eight warps read the
  same fragments (the window is exactly one rotation block);
- B: each warp streams its n-tile's eight k-tiles of the window through a
  per-warp `cp.async` ring (768/1024/1536/2048 B per window at 3/4/6/8
  bits), decodes its eight states per tile from the staged words (the
  exllamav3 `dq8` forms by bit width) into the two `n8` B fragments and
  runs `mma.sync` per 16-row A tile — the decode is shared by every
  A tile, so m = 64 costs the same weight stream as m = 1;
- epilogue: the warp's 16 x m partials into shared memory, one warp per
  row rotates the block's 128 outputs, scales by `1/√128` and `svh`, stores
  bf16 or fp32;
- split-K for the narrow sites (`wkv` 512, `wq_a` 1280, a `wo_a` group
  1024): fp32 pre-rotation partials in the caller's workspace, a reduce
  kernel that sums the splits in order and applies the output rotation;
  the split count a function of the shape alone, so a row's chain is the
  same at every m (the invariant the batch family relies on).

Two matrices off the same input in one launch (the `wq_a` + `wkv` pair,
the two `wo_a` groups) as the fp8 form has them.

Expected (unmeasured): the decode is DRAM-bound at the 3.5-bit stream —
about 4.5 instructions per weight on the decode (shift, mask, imul, dp4a,
half an hfma2) against the ~0.2 warp-instructions per weight the stream
rate allows at 233 GB/s, inside the issue budget with the pipelining of
the fp8 form.

### 3.3 The MoE slot kernels (`kernels/glm_moe.cu`)

`moe_slot_gate_up_swiglu_exl3` / `moe_slot_down_exl3`: the decode core at
m = 1 per slot with the slot's expert's tiles, `suh` and `svh`
(`MoeExpertView` gains the EXL3 fields). Gate and up for one 128-column
block in one block (16 n-tiles, two per warp), both rotated and scaled in
the epilogue, then the SwiGLU op for op as the fp8/fp4 kernels round it;
the down kernel rotates the slot's SwiGLU row by its expert's `suh`,
multiplies the expert's `w2` tiles, rotates and scales its 128-output
block and stores the fp32 slot row the existing weighted accumulation
sums. The shared expert is view-table entry `n_experts` (as the fp4 and
packed forms). The uneven slice (§2.3) is the view's own `rows`/`cols`.

The expert-run form (2026-10-23, `kernels/exl3_gemv.cu`): the slots run in
the expert-sorted order (`launch_moe_slot_order`), which now also emits at
each position the length of the equal-expert run starting there; the
rotate kernel lays the rotated rows out by position, so a run's rows are
contiguous, and the run's first block takes them all as one A tile — up to
16 rows on the deep-ring tile, up to 64 (the decode batch's bound) on the
64-row tile, a second launch that exists only above 16 token rows — while
the duplicates' blocks return. An expert several rows share is streamed
and trellis-decoded once; the per-slot form had re-read it per slot with
L2 serving under half (eight identical streams cost the slot kernels 4.9x
one stream's time, §7). Per row the core chain is the one-row form's, so
the act rows and the down rows (stored at their logical slots for the
accumulation) are bitwise the per-slot form's at any duplication.

The run groups (2026-10-23 evening): the order kernel also writes the
runs longer than 16 rows as a launch list after the run lengths — each
run cut into groups of up to 64 rows, an entry `position | rows << 16`,
−1 past the last (`glm_moe_launch.hpp`: `kMoeRunTileRows`,
`kMoeRunGroupRows`, `moe_run_groups_max`) — and the 64-row launch's grid
is that list's bound (`slots / 17 + 1` entries), not every position: at
forty rows the launch had put 1,400 blocks of a 64 KB-smem kernel on the
GPU to return at once, ~240 us a layer (the C8 trace, §7), and a run of
80 or 96 rows (sixteen slots' shared expert) is now two groups. The
16-row tile's launch is unchanged. The decode slot path at 80 and 96 rows
stays bitwise the host path (the MoE test's cases).

### 3.4 Prefill

The grouped expert GEMM over the route's segments
(`launch_moe_grouped_mma_exl3_*`): the decode core's structure with up to
four 16-row A tiles per block and the segments' rows gathered and rotated
by the segment's expert's `suh` as they are staged — correctness first;
its rate is the second round (a 128-row tile and a deeper B ring).
The dense sites run the same kernel in 64-row groups in the first version
(the weights re-read per group from L2 at the dense matrices' sizes); a
reconstruct-to-fp16 + tensor-core GEMM form for the large dense chunks is
the measured alternative if the groups fall short.

### 3.5 Everything else

The L2 prefetch windows span the tile bytes; the head reads its EXL3
matrix with the fp32-logit epilogue (no bf12 companion: the head is 6-bit
already); `main_proj`, the Engram `wkv`, the compressors and the indexer
projections take the dense launcher.

### 3.6 The decode batch past sixteen rows (2026-10-23 evening)

The template ships at sixteen slots on the family's 96-row decode batch
(`Dsv41Model::decode_rows_cap`, the engine's `kDecodeRowsMax` and the
pick, GEMM, CSA2 select and upload bounds that mirror it; sixteen
five-row DSpark blocks are 80 rows, the six-row block's 96). The
step's cost past a few rows is not expert bytes: at forty rows with one
stream's experts (the counting prompt's eight identical streams, the C8
trace of §7) the step was 91 ms against 38 at C1 — ~1.2 ms a row in
kernels that read no expert — and the forms below take it down. Every
form is bitwise its predecessor per row or a fixed function of the
request alone, so a row's chain does not depend on the rows beside it
(the engine gates: the group prefill's first step bitwise the prefills
alone, the 40-step decode's budget, the sixteen-slot loopback world).

* **The attention split groups** (`kernels/dsa.cu` `attn_flash_kernel<…,
  kGroup>`, `kAttnSplitGroup` 8; `kernels/dsa.hpp`): the decode window's
  eight splits and the main source's thirty-two publish a partial per
  split — 16 heads × 512 fp32 each, fifty megabytes a layer at forty
  rows, written by the kernel and read back by the finish at the DRAM
  rate (160 us each way). The eight split blocks of a group now take a
  ticket, and the last to arrive folds the eight partials from L2 with
  the finish's own formula (`mhat = max m_s`, `w_s = exp(m_s − mhat)`,
  `l = Σ w_s l_s`, `c = Σ w_s c_s`, in split order, the eight vectors of
  a column loaded together) into the group's partial
  (`m_grp_* / l_grp_* / c_grp_*` in the CSA2 layer's scratch, one per
  group) and `discard.global.L2`s the eight dead rows after a block
  barrier, so they never write back. The finish reads four main and one
  window partial per row instead of forty. The grouping is per request,
  so a row's merge is the same whatever the batch — a one-time change of
  the decode attention's rounding class (the two-level merge: relative
  l2 5e-8 against the flat combine; `dsa_test`'s split-group case pins
  repeat and first-rows-alone bitwise). A thread-block-cluster form
  (distributed shared memory; the GB10 runs clusters of eight) was
  measured first and kept out: clusters beyond the twelve co-resident
  ones schedule in coarse waves, +35 us a layer at ten to twenty rows.
  Standalone (cold partials, 300 keys, 32 splits), flat against grouped
  flash + combine: 5 rows 65 / 73 us, 20 rows 171 / 167, 40 rows 454 /
  315, 80 rows 917 / 744.
* **The router's tiled dots from sixteen rows** (`glm_moe.cu`): the
  decode form streamed the gate matrix once per (token, expert) warp, 76
  us a layer at forty rows; the prefill's 16 × 16 tile — bitwise the
  warp form, its own test — now serves decode batches of sixteen rows and
  more with the select as its second launch (44 + 4.5 us).
* **The mHC dots' token tile from sixteen decode rows** (`glm_mhc.cu`
  `kMhcDecodeTileMinTokens`): the per-coefficient fused form re-reads the
  coefficient matrix per token (80 us a site at forty rows); the four-
  token tile — bitwise the fused form, its deferred comb kept
  (`mhc_finish_block`'s flag), the tensor-core prefill form excluded —
  takes decode batches of sixteen rows and more. Level at forty rows (78
  us: ten blocks of four tokens are latency-bound where the fused form
  was L2-feed-bound); the many-row mHC form is open (§7).
* **One split chain for the tensor-core GEMV to 128 rows**
  (`mma_gemv.hpp` `kMmaGemvSplitRows`, `mma_gemv.cu`): the 65–128-row
  form had launched unsplit while rows up to 64 split by shape; past 64
  rows a row's reduction chain changed with its batch — sixteen slots'
  transcripts diverged at near-ties where twelve matched, caught by the
  sixteen-slot engine gate and bisected with the dispatch trace. The
  eight-tile form now splits like the narrower ones; the split count was
  already a function of the shape alone.
* **The graph-variant budget** (`bus_kernel.hpp` `kBusMaxGraphVariants`
  256): sixteen slots with eight batch families kept two of the three
  scheduled verify depths at 128 and paid a fifth row on code and prose
  at C1 (+2 ms a step); 150 variants keep three, 250 all five.
* The batch-map upload's word bound follows `kPickMaxRows`.
* **The verify schedule's cost curve, measured on the pack**
  (`engine.mtp_schedule_row_ms` 2.95, `engine.mtp_schedule_base_ms` 19.9;
  the template had carried the release pack's 5.2 / 31.1). With four depth
  options the schedule took depth 2 on steps where depth 3 accepted more
  — the C1 code class's tokens a step fell 3.15 → 2.90 at a level step in
  the first sixteen-slot campaign — because the curve overstated a row.
  The mode boots give the curve directly: C1 steps at 1 / 2 / 3 / 4 / 6
  rows are 18.5 / 25.8 / 28.8 / 31.9 / 37.6 ms on the code prompt (prose
  18.5 / 25.4 / 28.4 / 31.3 / 37.0), ~2.95 ms a row over a 19.9 ms base;
  the threshold the schedule applies falls from a 0.234 to a 0.133 prefix
  survival at the same value of time. The curve alone did not return the
  code class's tokens a step (2.93 at the lower threshold too): with every
  depth an option the policy's depth-2 decisions stand, and the confidence
  under-reads the third row on code; the morning's three-option set had
  rounded them up to depth 3. The new key `engine.mtp_schedule_options`
  (`docs/configuration.md`) caps the options at the same even spread the
  budget used to impose, and the template pins three — (1, 3, 4) through
  the evening's campaign of record, (1, 3, 5) since.
- **The fifth draft** (2026-10-23, late evening). The counting, code,
  table and JSON classes saturate the four-draft block: the head's prefix
  survivals stay high through all five positions (counting accepts
  4.96 tokens a step at depth 4, the most five rows can give) and the
  schedule had no deeper option. With `engine.mtp_depth` 5 and the same
  three-option spread (1, 3, 5), C1 legs on the sixteen-slot binary
  (`9a179b15`): counting 4.96 → 5.95 tokens a step, code 4.37 → 5.17,
  tables 4.73 → 5.20, JSON 3.45 → 3.60, math 3.83 → 4.23, prose and
  narrative unchanged (2.25, 1.88: the schedule stays at 1–3 rows there),
  at a 6-row step of 38.0–38.6 ms (2.95 ms a row over the 4-draft step).
  Per-stream decode: code +8 %, counting +11 %, tables +2 %, math +2 %,
  prose −1 %, narrative −1 %; the eight-class C1 mean +1.5 % and the
  two-stream mean +2.7 %. On the campaign classes: JSON 120.8 → 133.1
  tok/s, code 91.1 → 92.0, prose 68.5 → 67.2. Four options (1, 2, 4, 5)
  and five (every depth) measure the same within the repeat spread; the
  template keeps three (the variant budget: 44 captures an option at
  sixteen slots). Memory: the sixteen slots' six-row blocks are the
  96-row batch exactly.
- **The listed attention's split floor — measured, withdrawn** (2026-10-23,
  late evening). The decode attention splits a row's selected keys 32
  ways whatever their count, and a decode selection is at most
  `engine.index_topk` (512) keys, so every split holds a tile or less and
  the kernel pays for its partials (6 MB a source through L2 at six rows,
  merged by the group's last block and read again by the finish). A
  32-key floor on the chunk (the live splits ceil(count / 32), the rest
  publishing the identity and no c row) cut the kernel pair 30–50 % at
  3–40 rows standalone and read, on the fabric, C2 +2.7 %, C4 +7 %, C8
  JSON 276 tok/s — and on the C1 prose and chat prompts it changed the
  greedy transcript (a rounding class moves with the merge order) to one
  that drafts 7 % fewer tokens a pass at the same pass cost. A C1 prose
  or chat regression is not acceptable whatever the aggregate buys, so
  the floor is not in the tree; the partial traffic it exposed is the
  attention item of the step program below (one kernel a layer over both
  key sources), to be built with its transcript gates in place.

## 4. Loader, binding, config

- `quantization_config.quant_method == "exl3"` with `codebook == "mul1"`
  selects the pack: `Dsv41TextConfig::weights_exl3`; the binding table
  emits the EXL3 quadruple for every matrix of §1.1 (roles `Exl3Trellis`,
  `Exl3Suh`, `Exl3Svh`, `Exl3Marker`) and the §1.2 dtypes; the Engram
  tables are expected from the `engram_source` checkpoint (§6).
- The builder gains `load_exl3_rows` (an output slice: n-tiles + `svh`
  range) and `load_exl3_cols` (an input slice: k-tiles + `suh` range) and
  checks the marker, the 128-multiples and the bit width from the trellis
  shape; the resident structs carry `Exl3Matrix` beside the fp8/fp4 ones
  with a per-layer format tag.
- Geometry: `Dsv41LocalGeometry` carries the even slice's intermediate
  begin, the widest slice's count and the 128-aligned head range; each
  expert's slice is `exl3_expert_block_split`'s (§2.3).
- The resident image key: `loader_format()` 2 since the alternating
  slices (an image of the one-rule layout is stale and rebuilt).

## 5. Tests

1. `exl3_codec_test` (host): the host decoder against the §2.1 rules on
   synthetic tiles (every bit width, the ring wrap, the permutation), the
   host reference forward's algebra (rotation identities), and — with
   `--checkpoint-dir` — real tensors of the pack against the base release.
2. `exl3_gemv_test` (CUDA): the decode core against the host oracle at
   the pack's shapes and bit widths, m = 1..64, split and unsplit, the
   row-count invariance bitwise, the pair form, the fp32 epilogue as the
   unrounded bf16.
3. `glm_moe_test`: the EXL3 slot path and grouped path against the host
   MoE oracle with EXL3 expert views, the uneven slice at world 4.
4. `dsv41_loader_test` / `dsv41_model_test` / `dsv41_engine_test` /
   `dsv41_tp_test` on an EXL3 fixture (`--write-fixture` from the binding
   table: random trellis bits are a valid trellis; `o_lora` 128 and
   intermediate 640 so every axis is 128-blocked and the world-4 slice is
   uneven), the existing gates (chunk invariance, verify/rollback parity,
   graph == eager, worlds 2/4 loopback).
5. The forward fixture's host reference takes EXL3 matrices through the
   full reconstruct (fp64), so the kernel chain is compared at tolerance,
   as the fp4 family's.

## 6. Deployment

`deploy/cluster_deepseek-v4.1-flash-1017_exl3-3.5bpw_w4.example.json`: the
1017 template's keys plus `engine.engram_source` (the base snapshot's
model id, resolved through the HF cache like `model`). World 4 only.

## 7. Port record

- 2026-10-22: census, contract and this plan; the pack's download to the
  one node with disk (node 4, 673 GB free; nodes 1 and 2 hold 24/27 GB)
  streaming through the head (the workers have no internet); the decoder
  check of §2.4 (results below as they land).
- 2026-10-22/23, built (every piece on the shared cores, no new family):
  the resident view and host codec (`models/exl3_matrix.hpp`), the device
  codec (`kernels/exl3_codec.cuh`) and the decode / grouped / MoE slot
  launchers (`kernels/exl3_gemv.cu`; a launch is a rotate kernel and the
  streaming GEMM, plus one reduce when split; a site hands the launcher a
  workspace sized by `exl3_gemm_ws_bytes_for`); the MoE layer's EXL3
  branch (decode: rotate slots → gate/up/SwiGLU → rotate → down into the
  existing accumulation; prefill: the grouped kernels with the gather
  forced); the config (`weights_exl3`, the k-map beside `config.json`,
  the 128-multiple checks), the binding table's EXL3 quadruples and
  checked F16 / F32 natives, the loader's row / column / column-range
  slices (whole 128-blocks; `exl3_block_split` for the intermediate and
  the head), the Engram tables through the stream's extra-shard-directory
  hook; the attention layer (`Csa2Config::exl3`, one workspace span of the
  layer scratch sized over its seven sites, every projection site branched,
  the windows prefetching the tiles), the Engram projection, the model
  (`head_logits` through the EXL3 head, the draft's main projection, the
  prefetch windows; the bf12 head pack and the draft-head screen stay off —
  there are no bf16 head bytes); the serve key `engine.engram_source`
  (resolved like `--model`, required for an EXL3 pack, refused for other
  families); the numpy reference's trellis decode (`load_exl3`, pinned to
  the host codec's real tile); the fixture switch `DGPP_DSV41_FIXTURE=exl3`
  and the `_exl3` ctest variants of every dsv41 suite (the forward chain's
  reference dumps included). Tests: `exl3_codec_test` 6/6,
  `exl3_gemv_test` all shapes, `glm_moe_test` (three EXL3 cases),
  `dsv41_loader_test` (five EXL3 cases); the model-level suites' results
  land below.
- The pack itself, checked offline on node 4 (2026-10-23): the binding
  census (`dsv41_bind_check`, headers only) matches 192,495 tensors with
  their dtypes and shapes, nothing unexpected, exactly the four Engram
  table tensors missing (the base release's); the serve binary's
  `--memory-plan` on the resolved template exposed one defect the fixture
  could not — the k-map's JSON text was a temporary while its parsed
  values (string views into it) were read, so every string key dangled —
  fixed in `Dsv41TextConfig::from_json_file`. With it, the census through
  `--engram-source deepseek-ai/DeepSeek-V4.1-Flash-1017` binds all 192,499
  tensors (47,900 EXL3 matrices), and the template's memory plan at world
  4 fits: rank 0 holds 68.0 GiB of resident weights (87.5 GiB in all with
  the 14 GiB prefix arena and the 1M-token pool), rank 3 55.1 GiB (74.6
  GiB in all), against 116.7 GiB free per node.
- The model-level suites on the EXL3 fixture (2026-10-23): the forward
  chain passes the release fixture's strict teacher-forced budgets once the
  numpy reference models the engine's one fp16 rounding (exact-double
  weights left layers 2–3 at the l2 budget's edge with a few hard
  elements); the decode path matches the prefill path at every layer
  within 0.3–0.6 % for every row whose selections agree; every larger
  deviation the suites saw coincided with a certified selection flip (the
  coded index query differs). The random EXL3 fixture's logits are
  near-tied — top-2 margins of 0.004–0.25 on rows of rms 0.29, against
  the release fixture's 0.01–1.4 — so a flip, which moves a row's logits
  by up to 0.4 of their rms on either fixture, takes the argmax with it
  where the release fixture's margins absorb it. The suites now state
  that regime instead of assuming the release fixture's draw: the model
  test's prefill-form, decode-step and verify-row comparisons exempt a
  certified flip (as its decode audit already did), the decode test's
  first-flipped-row bound is the flip's move (0.5, from 0.1), and the TP
  test's fold floor is 5 % of the layer's rms (four bf16 partials
  cancelling on isolated near-zero channels at world 4 reached 2.4 %).
  The engine test keeps HEAD's exact comparisons (the graph, DSpark,
  scheduled, six-slot and group-prefill transcripts equal the eager
  engine's token for token on both fixtures): the port had loosened them
  to a near-tie rule for a day, and that rule hid the graph-table defect
  recorded below. The release fixture shows the same cross-form regime
  (its prefill tile-vs-streaming gaps run 4e-4 at layer 0 to 6.5e-2 at
  layer 7 with a last-row selection flip its margins absorb). Defects found by the suites on the way:
  the release fixture's F32 draw had been rounded to bf16 with the EXL3
  natives (restored exact: it moved the fixture's near-tie selections),
  and a test helper indexed a one-row decode's selections at the forward's
  row. Pre-existing on HEAD a24e05b5, not of this port: `pdl_wait_audit`
  (the Flint sink-attention kernels) and `serve_test`'s
  `serve_edge_reasoningAliasesAndSwitchOnlyModels` (a 200 where a 400 is
  expected), both reproduced on a clean export of HEAD.
- Fabric state at 2026-10-23 01:00: the pack is complete on node 4 (44
  shards, sha256-verified) and copying to node 3 (442 GB free); nodes 1
  and 2 hold 23/27 GB free against the 240 GB pack (their 812–938 GB
  resident-image caches are mostly images last read on 2026-10-17/18) —
  the world-4 boot waits on that space.
- 2026-10-23 05:00–05:40, the fabric: on the user's instruction the
  images not read since 2026-10-18 were deleted from nodes 1 and 2 (612
  and 502 GB; production's two Qwen images kept), the pack copied node 4
  → node 1 and node 3 → node 2 (four ssh streams, ~1.4 GB/s, three
  minutes each, every file's size verified; all four nodes hold revision
  04a492fc), production taken down for the window, and the release binary
  built (`build-release`, source a24e05b5 with the port's working tree).
  The first boot builds the resident images: rank 0's 43 layers (71.5 GB)
  in 247 s, the peers' (55–71 GB) at ~90 MB/s, so the 120 s rendezvous
  wait cut the peers twice and the third boot ran with
  `--rendezvous-timeout-ms 900000` through the launcher's knobs; with the
  images present a rank restores in ~27 s and the world listens in ~140 s.
- The defect the first requests found (2026-10-23 05:22): the first
  token after a prefill was right and confident, the text then degraded
  within a few tokens (`The capital of France is` → ` Paris.<Route (
  word`); identical with and without the drafter, and right with the
  decode graph off. `GlmMoeLayer::prepare_graph_table` — the per-slot
  expert view table the decode graph reads — wrote the routed EXL3 views
  but had shared-triple branches for the NVFP4 and packed-int forms only,
  so every graph step ran each MoE layer's shared expert on a stale view;
  the eager table (`upload_expert_views`) had the EXL3 branch, hence the
  right prefill and eager decode. Fixed with the missing branch; the MoE
  test's EXL3 decode case now runs the graph table too (bitwise the host
  chain, `glm_moe_test`), the engine test's exact comparisons are back
  (above) and pass on both fixtures, and the template as shipped (graph,
  DSpark depth 4 scheduled) answers right on the pack: ` Paris.`, the
  counting and weekday continuations, a correct Rayleigh-scattering
  paragraph, an iterative Fibonacci, 180/2.5 = 72 km/h, at 62–97 tok/s
  wall for single short requests. Lesson kept: a comparison between two
  engines on the same kernels is exact or it is a defect; the near-tie
  regime belongs only where two kernel forms legitimately differ.
- The campaign of record (2026-10-23 05:41–06:41 UTC; source a24e05b5
  plus the port's working tree, binary c7efb833f88a06e3; the release's
  set — the five DSpark mode boots included): every phase ok, 7/7
  launches with matching operation streams, every rank at zero swap
  before and after, the 12 cold probes at zero cached tokens. Decode C1
  65.0–105.0 / C2 90.9–141.8 / C4 115.5–156.4 / C8 91.1–137.9 tok/s
  against the release template's 53.5–89.4 / 75.5–121.9 / 94.7–130.3 /
  83.8–139.0; the plain pass 20.0 ms against 23.9; the context matrix
  36.21 → 51.39 ms a pass from a short prompt to 512K against 43.12 →
  60.35; cold prefill 1.225 / 3.489 / 13.607 s against 1.006 / 2.638 /
  10.024 (§3.4's first prefill version; its second round is the open
  work); HumanEval 159/164, GSM8K 294/300, extraction 100/100 against
  157 / 295 / 100. The rows are in docs/benchmarks.md and the card's
  Measured section. Production (the Qwen FP8 world) restored at 06:43 UTC.
- The decode and prefill program (2026-10-23 from 07:00 UTC; the
  mandate: decode and prefill throughput on this pack, every lever judged
  inside the step's schedule rather than one kernel at a time). The
  morning's campaign: C1 67.0 / 91.5 / 105.0 / 93.1 / 65.0 by
  class (decode-only), C2 90.9-141.8, C4 115.5-156.4, C8 (six live)
  91.1-137.9; prefill 1,650 / 2,280 / 2,350 / 2,340 tok/s at 2K / 8K /
  32K / 128K — the aggregate past four streams and the short-prompt
  prefill are where the pack trails the most.
- The step's structure on the pack (nsys node traces of rank 0, the
  campaign's binary, C1 code at the schedule's ~3.5 verify rows: 39.0 ms
  a step under the profiler; the plain one-row step 21.2; C4 code 80.9):
  the EXL3 slot kernels stream at the DRAM ceiling once the grid fills the
  SMs — gate-up 290 us a layer for ~69 MB (238 GB/s), down 155 for ~34 MB
  (222) — so the marginal verify row IS its bytes (the campaign's mode
  boots: 20.0 ms at one row, then 4.3 ms a row through six; the floor for
  six disjoint experts on a 640-wide rank is 4.4). The one-row gate-up
  runs at 72 % (35 blocks for 48 SMs: 140 / 122 us a layer for 24.6 /
  19.7 MB), the down at 100 % (280 blocks). The rest of a step: the
  dense attention GEMVs 4.2 ms (273 launches of 15.5 us, L2-fed by the
  prefetch windows: 1.2 GB a pass would be 5.2 ms cold), the collectives
  4.5 ms (94 x 48 us; 91 us each at C4's ~16-row payloads: 8.7 ms), the
  small kernels ~7.5 ms of which the EXL3 chain's own rotate and
  split-reduce launches were 2.0 (289 + 279 + 86 launches of 2-8 us), the
  Engram stage wait 0.5, main-stream gaps ~2.3; the prefetch windows 15 ms
  of side-stream kernel time. The byte floor of a one-row pass is ~12 ms
  (routed 4.4, shared 1.3, dense 5.2, head 0.5, router 0.7) against 20.0
  measured.
- Closed with numbers, the prefetch windows (C1 legs, three repeats, equal
  tokens a pass): as shipped 34.48 / 38.97 / 28.49 ms a pass code / JSON /
  prose; `--no-l2-prefetch` 37.02 / 41.43 / 31.18 (the windows are worth
  2.5-2.7 ms a pass, 7-9 %); a 24 MiB budget 34.75 / 39.25 / 28.67; the
  full boundary rate 35.12 / 39.59 / 29.40. The template's 18 MiB light
  stays.
- The fusion of the EXL3 chain's small launches, built and measured the
  same morning. (1) The split form's reduce folded into the GEMV — the
  last split block of an output block to arrive (an arrival counter per
  block) sums the splits in split order, rotates, scales, stores; bitwise
  the separate reduce. Two defects of the first form, both caught by the
  dsv41 suites and never by the kernel's own parity test: a static
  `__shared__` word pushed the 99 KB instantiations past the opt-in limit
  (`cudaFuncSetAttribute` refused), and the counters sat after the
  partials, where a narrower site's partials landed on a wider site's
  counters in the shared per-layer workspace — and the model's two sites
  had passed the cuBLASLt workspace, which cuBLASLt writes freely. The
  counters now live in a fixed 1 KB region at the head of every EXL3
  workspace, zero between launches (the owner zeroes the workspace once at
  allocation, the last split block resets its own), the model's head and
  DSpark main projection have a private workspace, and `exl3_gemv_test`
  shares one workspace across its shapes and repeats every launch
  bitwise, as the layers share theirs. (2) The A-row rotation inside the
  GEMV's stage (the raw bf16 rows staged by cp.async, each 128-k window
  rotated in place by the matrix's suh — bitwise the rotate kernel), first
  with its own barrier, then pipelined (the next window's rows rotated
  during this window's compute, the suh in registers a window ahead, no
  barrier of its own, the ring deepened to eight stages): both forms
  SLOWER, 34.48 / 38.97 / 28.49 -> 41.0-41.5 / 47.1-47.3 / 33.7-34.2 ms a
  pass, the plain step 20.0 -> 21.1. The trace diff names the mechanism:
  every kernel that rotates in its stage runs 30-60 % longer (gate-up 290
  -> 390 us a layer, down 155 -> 199, the dense GEMV 15.5 -> 24.7 us a
  launch) while the removed launches were worth 2.0 ms — the rotating warp
  is also a computing warp, so its rotation sits on the block's critical
  path at every window, and these blocks are not DRAM-slack enough to
  absorb it (registers 48-64, no spills: the work itself). Reverted: the
  rotate kernels stay ahead of the GEMV and the slot kernels; the fused
  reduce stays. Lesson: a per-window cost inside a streaming block is
  paid by every block on every window; a launch saved is paid once.
- Kept from the same morning, measured together on one binary (the C1
  legs against the same session's baseline 34.48 / 38.97 / 28.49 ms a
  pass code / JSON / prose and the plain step's 20.0; the images rebuilt
  for the new layout, `loader_format()` 2): (1) the fused split reduce;
  (2) the deep cp.async ring (eight stages where the budget holds them);
  (3) the balanced expert slices (§2.3). Legs: code 33.73 at 3.11 tokens
  a pass (92.2 tok/s), JSON 38.50 at 4.25 (109.4, +2.6 %), prose 29.00 at
  1.93 (66.6), plain 18.93 (−5.4 %) — the slices move the TP partial sums,
  so the accepted rows per pass shift by a tolerance class and the
  comparison is per token. The trace diff against the morning's: rank 0's
  slot kernels −7 % a layer at ~3.5 rows (gate-up 291 → 272 us, down 155
  → 142) and the one-row gate-up −24 % (140 → 106 us at 4 bits, 122 → 89
  at 3: the deep ring lifts the 35-block grid from 72 % to ~95 % of the
  DRAM rate), the separate reduce launches gone (−0.57 ms); against
  that, rank 0's collectives +10 us each at ~3.5 rows and +17 at one row
  (it is no longer the rank every fold waits for: with the remainder
  blocks alternating, the heavy pair changes from layer to layer and the
  step pays the expected maximum of two binomials, 27.7 blocks a row
  against the old fixed 30 and an even 27), the dense GEMV +2.5 us a
  launch (the last block's split loop, bounded at run time, serialized
  its L2 round trips — unrolled next), the Engram stage wait +0.1. Net at
  C1 ~−2 % a pass, −5 % at one row; the expected-maximum tax is inherent
  to any contiguous whole-block split of 18 blocks over 4 ranks.
- Prefill, the same morning (cold probes, two repeats, the same prompts
  across legs; the campaign's prompts were shorter, so per token): the
  chunk policy is not a lever — a lone prompt already reaches the 4,096-
  token idle ceiling by its third tick (`prefill_idle_floor_tokens` 4096
  with `prefill_initial_tokens` 1024 moved nothing: 1,225 / 3,847 / 14,536
  ms against 1,225 / 3,887 / 14,513 at 2K / 8K / 32K). The 8K trace's
  dense sites ran 64-row A tiles (the weights re-read T/64 times, 0.74 s of
  4.1 s): the dense form now takes a 128-row tile above 64 rows (kMT 8, two
  stages in the smem budget; 8-bit launches keep 64-row groups), bitwise,
  measured −2.5 % at 8K and 32K (0.447 → 0.441 ms a token at 8K, 0.426 →
  0.414 at 32K; 2K 0.58 → 0.57; 512 0.83 → 0.81). The day's decode levers
  left prefill level per token (the base leg read +2–5 % at 8K against the
  campaign on 7 % longer prompts, level at 32K). Per token the pack now
  prefills at 1,760 / 2,270 / 2,420 tok/s at 2K / 8K / 32K: the
  short-prompt floor is the next prefill item (a 2K trace taken).
- The short-prompt prefill (2026-10-23, 2K cold probes): a 2,100-token
  prompt ran as two 1,024-token ticks (the first tick is
  `prefill_initial_tokens`, 256 by default, grown by the controller);
  `prefill_initial_tokens: 4096` (the busy limit still caps it, so it acts
  only with nothing decoding — prefill_policy.hpp) runs it as one tick:
  1,199 → 1,167 ms at 2K (−2.7 %), 3,791 → 3,755 at 8K (−1 %), 32K level.
  The merged chunk saved little because the routed experts a chunk reads
  are far fewer than all 384 on real text (the grouped gate launch at 4
  bits averaged 1.19 ms against a 2.7 ms floor for every expert's slice),
  so two chunks re-read less than twice the weights. The key goes into the
  template with the schedule re-fit. The 2K floor itself (0.55 ms a token
  against 0.41 at 32K: the per-walk costs — the folds' fixed part, the
  Engram gather, the rotate_segments copies, the attention over a short
  ring) is the open short-prompt item: a 3K prompt at 0.55 ms a token is
  ~1,800 tok/s against ~2,400 from 8K up.
- The decode batch's cap (2026-10-23, the aggregate past six streams):
  the family's `decode_rows_cap()` was 32 — six DSpark slots, since each
  slot's block walks five rows whatever the verify depth — and a
  sixteen-stream server is the shape to serve. Three bounds moved to the
  engine's 64
  (`kDecodeRowsMax`): `Dsv41Model::decode_rows_cap()`, the CSA2 layer's
  `max_decode_rows` check, and the DSA select workspace's layout rows
  (`kSelectLayoutRows`, the keys and histograms laid out for the cap); the
  memory plan at world 4 reads 81.33 / 81.38 / 81.48 GiB at 6 / 8 / 12
  slots (the balanced slices had taken rank 0 from 87.5 to 81.1), so twelve
  slots cost 0.15 GiB. Legs on one binary (decode tok/s, two repeats, code
  / JSON): six slots at C8 (six live, two queued) 126.7 / 134.5; eight
  slots at C8 153.6 / 179.7; twelve slots at C4 140.1 / 164.1, C8 154.0 /
  174.7, C12 167.1 / 180.9 (210 ms a pass for 38 tokens: 48 verify rows).
  The arithmetic of that regime: 48 rows pick 288 expert slots that cover
  ~203 of 384 experts, so with the weights read once per expert the step
  streams ~40 GB a rank — 171 ms at the DRAM rate — plus the dense stack
  and the fixed costs, ~190 ms; the measured 210 is within 10 % of that
  floor (a 48-row round of independently routed streams cannot run under
  ~150 ms even at the part's nominal 273 GB/s: the distinct experts'
  bytes alone). Past twelve streams the cap (64 rows) is the next
  wall: C16 at four rows a stream needs 64.
- Twelve slots against six at C1 (three repeats, the same binary): code
  34.81 / JSON 38.48 / prose 29.75 ms a pass against 33.89 / 39.04 / 28.99
  — within ±2 %, mixed in sign — so the template takes twelve slots
  (`max_concurrency` 12, `queue_limit` 16; with `prefill_initial_tokens`
  4096 for the lone prompt's first chunk). The C12 code trace on twelve
  slots (191.6 ms a step under the profiler, ~36 verify rows): the slot
  kernels 108 ms (2.86 ms a layer at 4 bits against a ~3.1 ms floor for
  the ~165 distinct experts those rows pick — the expert-sorted slot
  order lets L2 serve a row's duplicate of another row's expert, so the
  decode slot kernels sit at the deduplicated byte floor at high
  concurrency too), the collectives 22 ms (95 x 232 us: a ~400 KB row
  block per rank each, wire-bound on the host-proxy transport — a
  reduce-scatter / all-gather form would halve the per-rank wire bytes at
  this payload and lose at C1's 10 KB, a payload-keyed choice for a bus
  day), the attention 20 ms (the flash kernels and the finish scale with
  rows), the dense 128-row-tile GEMVs 7.8, mhc_dots 7.3, the prefetch
  windows 23 on the side stream.
- The verify schedule at twelve streams (C12, twelve slots, two repeats,
  decode tok/s code / JSON): the template's adaptive schedule 167.1 /
  180.9 (172 ms a pass at 28.8 tokens / 210 at 38.1), fixed depth 3 167.2 /
  194.5 (206 at 34.4 / 193 at 37.6), fixed depth 4 156.7 / 189.9. The
  schedule's constants are the release template's pass costs (base 31.1,
  5.2 ms a row); at twelve live it verified too few rows on code and too
  many on JSON (the same tokens for a 9 % longer pass) — the re-fit to the
  pack's curve (base 18, 4.3 ms a row) is measured next at C1 and C12.
- The re-fit measured (base 18 / 4.3 ms a row, twelve slots, two repeats):
  C1 code 89.7 / JSON 107.8 / prose 64.1 tok/s against the shipped
  constants' 90.4 / 110.5 / 65.9; C12 164.2 / 176.6 against 167.1 / 180.9 —
  no better anywhere, so the template keeps base 31.1 / row 5.2 (the
  schedule's lambda adapts to the measured pass, and the constants only
  shape its prior). A fixed depth 3 would take JSON at C12 (+7.5 %) and
  lose prose at C1 (59 against 67 tok/s): the adaptive schedule stays.
  Closed with numbers.
- The campaign of record on the finished template (2026-10-23 10:46–11:42
  UTC, binary `dde85abfaa953cc1`, source `a24e05b5` plus the port; every
  rank at zero swap before and after, zero cached tokens in the 12 cold
  probes, matching operation streams in 7/7 launches, the plain boot's
  transcripts identical to the default's in 5/5 classes, 9/9 API checks,
  isolation identical): decode 66.4–110.0 / 87.8–146.5 / 111.0–158.3 /
  136.8–174.8 tok/s at C1 / C2 / C4 / C8 against the morning's six-slot
  65.0–105.0 / 90.9–141.8 / 115.5–156.4 / 91.1–137.9 — C1 code 89.0, JSON
  110.0, math 101.6, prose 66.4 (35.35 / 38.64 / 35.87 / 29.54 ms a pass
  at 3.15 / 4.25 / 3.70 / 1.96 tokens); the C8 cell eight live streams
  against six live and two queued: prose 91.1 → 136.8, code 131.3 →
  158.5, JSON 137.9 → 174.8, math 119.3 → 162.2, chat 96.0 → 148.2 (the
  step 87.7–164.4 ms for 12.0–28.7 tokens); the plain one-row pass
  19.0–19.4 ms (20.0 in the morning); cold prefill 1.167 / 3.420 / 13.342
  s at 2K / 8K / 32K (1.225 / 3.489 / 13.607), the context matrix 35.34 →
  52.48 ms a pass from a short prompt to 512K (36.21 → 51.39), its prefill
  0.265 → 345.5 s (0.274 → 350.7); HumanEval 159/164, GSM8K 293/300,
  extraction 100/100. The rows replaced the morning's in docs/benchmarks.md
  ("1M compressed KV, 12 slots"); the card keeps both beside the release's.
  Open after the day: the fixed part of the step (the one-row pass 19.0 ms
  against its ~12 ms byte floor: 94 collectives at 48 us, ~7 ms of small
  kernels and gaps — the pipelined half-batch program's territory), the
  reduce-scatter / all-gather collective for the large payloads at C8–C12
  (232 us each, 11 % of a 48-row step), the Engram decode prestage
  (0.2–0.5 ms), the short-prompt prefill floor and the dense prefill GEMM
  form, the 64-row cap at sixteen streams.
- The expert-run slot form (2026-10-23 afternoon, §3.3). A cell method
  worth measuring beside the campaign's independent streams sends, at
  concurrency C, C copies of ONE prompt behind a per-stream tag (greedy,
  thinking off, 200-token answers; its aggregate is tokens over the batch
  wall with the first token's wait in — the wall table's definition),
  so its streams route identically. A scratch replica of that cell method
  on our endpoint (nine prompts, C1..C16, two repeats) read, on binary dde85abf, a step of 166 ms at C8 and 240 at
  C12 on the counting prompt — the one whose eight streams stay identical
  token for token — against 38 at C1: the same distinct experts, 4.3x the
  time. The C8 trace of that cell (rank 0, nsys): the slot kernels 90 ms a
  step against 18.6 at C1 (gate-up 1,309 us a layer against 300, down 855
  against 160), the collectives 22.5 (95 x 235 us), the attention 19, the
  dense 128-row GEMVs 10 — so a duplicate of an expert across slots was
  streamed and trellis-decoded again per slot, L2 serving under half. The
  per-slot kernels had been at the distinct-expert byte floor only where
  duplicates come in pairs (C12 independent streams, 216 picks on ~165
  experts), not where they come eight deep. The form built: the order
  kernel emits each position's equal-expert run length, the rotate kernel
  lays rows out by position, the run's first block takes its rows as one
  A tile (16-row tile below 17 rows, 64-row tile above — a second launch
  only when the batch has more than 16 token rows), the duplicates' blocks
  return, the down rows scatter to their logical slots; bitwise the
  per-slot form per row (the MoE test's decode case at 17 / 40 / 64 rows
  with 4-8 experts, every width pair; the dsv41 suites; 54/54). Measured
  on one boot (binary 6f8bccfa): the campaign-method legs C1 code 35.35 →
  32.18 ms a pass (97.8 tok/s, +10 %), JSON 38.64 → 35.35 (120.2, +9 %),
  prose 29.54 → 28.51 (68.8, +4 %) — the shared expert's five-row run and
  the draft block's own duplicates read once; C8 code 139.9 → 122.2 ms a
  step (158.5 → 191.1 tok/s), JSON 164.4 → 117.9 (174.8 → 227.9), prose
  87.7 → 73.6 (136.8 → 166.9). The cell method, mean of the eight prompts,
  engine decode / their aggregate: C1 94.8 / 82.9 (88.7 / 78.3 before), C2
  144.8 / 125.7 (125.3 / 111.5), C4 208.1 / 180.0 (157.5 / 141.0), C8 295.3
  / 250.6 (184.2 / 166.0), C12 328.5 / 277.6 (192.0 / 173.6), C16 242.0 /
  206.8 (151.3 / 136.8: twelve live and four queued, 2.2 s to their first
  token); the counting cell's step 92 ms at C8 (166 before) and 118 at C12
  (240). The C16 cell is the twelve-slot template's wall: sixteen live
  streams need an 80-row decode batch (five rows a slot), and a run longer
  than 64 rows (the shared expert's) needs the run split into 64-row
  groups — the next lever. The campaign of record re-ran on this binary
  (12:56–13:45 UTC, every gate green; the rows in docs/benchmarks.md):
  decode 70.6–119.3 / 96.7–170.3 / 126.4–183.7 / 167.7–224.0 tok/s at C1
  / C2 / C4 / C8 (C1 prose / code / JSON / math / chat 70.6 / 96.2 / 119.3
  / 111.3 / 70.9; C8 167.7 / 200.8 / 224.0 / 208.3 / 177.9) against the
  morning twelve-slot campaign's 66.4–110.0 / 87.8–146.5 / 111.0–158.3 /
  136.8–174.8; the plain pass 18.9 ms; prefill 1.166 / 3.398 / 13.326 s
  (level); the context matrix 33.18 → 50.58 ms a pass to 512K (35.34 →
  52.48); quality 159 / 293 / 100 (unchanged).
- The multi-row program (2026-10-23 evening, §3.3's run groups and §3.6).
  The forty-row trace of the counting prompt's identical streams named the
  step's cost past a few rows: the attention's split partials 20 ms a
  step (the window and main flash kernels writing fifty megabytes a
  layer, the finish reading them: 8.2 + 3.8 + 8.1), the collective 11.8
  (123 us each: 100 us of transport for 423 KB a peer at ~12.7 GB/s a
  direction, the ranks' skew under 1 us on identical work), the 64-row
  dense tile 8.5 (32.8 us a launch against 18 at one row), the mHC dots
  6.9 (80 us a site), the 64-row slot launches 9.6 doing nothing (1,400
  returning blocks), the router 3.3 (76 us). Built: the run-group launch
  list, the 96-row decode batch, the attention split groups (first as
  thread-block clusters — the kernels ran 50 / 85 us against 20 / 19 at
  five rows, C1 +2 ms a step, and the standalone bench showed the merge's
  barriers losing 35 us a layer at ten to twenty rows — then as the
  last-block merge in L2 with the dead rows discarded), the tiled router
  and mHC dots from sixteen rows. Two defects the gates caught and the
  bisections named: the discard racing the merge's own reads (a thread
  ahead discarded lines a thread behind was loading — the group prefill's
  first-step gate and the 40-step budget; the unit test and the memory
  checker had passed on timing) and, at sixteen slots on the release
  fixture only, the tensor-core GEMV's 65–128-row form launched unsplit
  (the dispatch trace: fp8 CSA2 sites at m = 80 on the eight-tile form;
  fourteen slots matched, fifteen were flaky, sixteen diverged at slot 0's
  fourth token). The incast probe (`ib_write_bw`, 212 KB writes into one
  node): one flow per PCIe function 105 Gb/s, three into one function 112
  aggregate, the bus's six-flow pattern 184 Gb/s — forty rows' 1.27 MB
  lands in ~55 us of wire and the collective's other ~45 us is fixed
  cost, so a reduce-scatter form (a second fixed round for half the bytes)
  is closed on the numbers at these payloads. Measured on binary
  `0196c9a4ca11f004` (one boot per template): the campaign-method legs C1
  code 32.09 / JSON 35.12 / prose 28.59 ms a pass (the morning's 32.18 /
  35.35 / 28.51 — level at equal rows), C8 code 122.2 → 111.5 ms a step
  (191.1 → 206.1 tok/s), JSON 117.9 → 112.3 (227.9 → 240.7), prose 73.6 →
  72.2; the forty-row counting step 91 → 82.5 ms and the sixty-row 118 →
  102 (the second trace's reconciliation: the finish 8.1 → 0.5 ms a step,
  the router 3.3 → 2.1, the down's empty launch 4.1 → 1.8; the mHC tile
  level — ten blocks of four tokens latency-bound where the fused form
  was L2-feed-bound — and the gate-up's long-run launch unchanged because
  its cost is the shared expert's forty-row run streamed by its five
  output blocks, not the empty ones: the next two multi-row levers, with
  the 64-row dense tile's rate); on the sixteen-slot template sixteen
  identical streams decode at 128 ms a step (the first token in 0.7 s)
  where the twelve-slot template queued four. The sixteen-slot
  template's C1 ran 2 ms a step slower until the variant budget kept its
  third depth option (§3.6). The C1 trace on the finished binary: 35.2 ms
  a step on the counting prompt (35.4 before the program), the two
  attention kernels +10 us a layer against the flat form (the group's
  last block reading 512 KB from L2 — 16 loads in flight a thread since)
  against the finish's −6 and the write-back the discard spares.
- **The fifth draft (2026-10-23, late evening; §3.6).** The five-draft
  block with the schedule's three options (1, 3, 5), measured on the
  sixteen-slot binary: C1 tokens a step on
  the per-class legs counting 4.96 → 5.95, code 4.37 → 5.17, tables 4.73
  → 5.20, JSON 3.45 → 3.60, math 3.83 → 4.23 (prose and narrative stay at
  2.25 and 1.88 — the schedule holds them at one to three rows), the
  eight-class C1 per-stream mean +1.5 %, two streams +2.7 %; campaign C1
  JSON 120.8 → 133.1 tok/s, code 91.1 → 92.0, prose 68.5 → 67.2 (the
  prose and chat passes unchanged at 29.3–29.5 ms, four or five drafts
  alike); the eight-class means C1 agg 85.7 → 86.6 (per-stream 98.2 →
  99.7), C2 130.6 → 134.2. The attention split floor measured the same
  night is recorded in §3.6 and withdrawn (a C1 prose transcript that
  drafts 7 % less). The campaign of record on the shipped template
  (binary `9a179b15a6de02fa`, 2026-10-24 00:06–00:54 UTC, all gates
  green; the record `dsv41-1017-exl3-3.5bpw-16slots-d5_2026-10-23`):
  C1 prose 70.7 / code 92.0 / JSON 134.2 / math 111.4 / chat 70.1 tok/s
  (the depth-4 sixteen-slot campaign on the same binary: 71.0 / 91.6 /
  121.5 / 112.1 / 71.5), C2 95.7–182.4, C4 127.8–206.6, C8 165.0–247.7,
  cold prefill 1.188 / 3.446 / 13.331 s, context 34.70 → 52.38 ms a pass
  to 512K, HumanEval 160/164, GSM8K 295/300, extraction 100/100. The rows
  are in docs/benchmarks.md and the card's Measured section.
  **Where the one-stream step's time sits now** (the C1 traces of
  2026-10-23 at one and five to six rows, the kernels on the main
  stream, which is kernel-time-bound: its busy time equals the step):
  at one row (18.9 ms) the slot experts 5.6 ms, the dense GEMVs 4.9
  (251 launches a step at 17 µs), the collectives 3.8 (84 at 45 µs), the
  mixes 1.6 (three launches a mix: dots 8.5 µs, comb 8.9, update 2.2),
  attention 1.4, the router 0.4, rotations 1.1; at five to six rows
  (38 ms) the experts 15–17, dense 6, collectives 4.4–5.5 (95 at 46–58
  µs), mixes 2.2, attention 2.5 (before the floor), the draft stages
  and picks ~1.5. The fixed part — what the step costs beyond its
  expert and dense bytes — is the collectives' per-call latency and the
  mixes, and both have physical floors well below where they sit: a
  one-hop RDMA write lands in 2.9 µs plus 0.11 µs a KiB (the fabric's
  transport floors, measured 2026-10-19; the bus's claim, post, doorbell
  and acknowledgement round trips are the 45 µs), and a mix's dots are
  2 MB of weights in L2. The levers, in the order of their size at
  one row, each with its mechanism: (1) the collective's fixed latency —
  a pre-posted receive ring with sequence numbers in place of the
  per-collective claim and acknowledgement, the fold done by the
  consumer kernel as it reads, the consumer launched as a programmatic
  dependent so its wait overlaps the producer's tail: ~2 ms a step at
  every row count; (2) the mix's stream dots issued on the side stream
  under the collective and only the gathered partial's contribution
  added after it (the dots are linear in the streams; a rounding-class
  change for every token, so a gate with a control): ~1 ms; (3) one
  attention kernel a layer over both key sources (the window ring and
  the selected keys as two segments of one list, the finish folded into
  the last block's merge): ~0.7 ms at one row, ~1 ms at six; (4) the
  per-layer dense projections as one grouped launch (wq_a, wkv and the
  compressor; wq_b and the indexer's) instead of 6.3 launches a layer:
  ~1 ms; (5) the short prompt's prefill — 150–190 ms for 47–67 tokens,
  GPU-busy throughout, its bytes the touched experts' — and the first
  token's emission at admission rather than after the first step.

### Group the EXL3 query and KV projections

On the two-rank decode trace, every target layer ran separate
rotate and GEMV kernels for the six-bit `wq_a` and `wkv` matrices.
The independent projections consume the same hidden rows and use
different input scales. At four target rows their GEMVs occupied
26 µs per layer, rising to 61–62 µs at 48 rows. The complete sequence,
including two norms and KV RoPE, used seven kernels with 3.7 µs of
median gaps at four rows and 6.4 µs at 48 rows. These are local
stream timings. Other streams can hide part of these gaps.

The grouped candidate runs both input rotations in one launch
and both GEMVs in a second. It retains each matrix's rotation,
the split count and FP32 sum order, the packed weights, and the
existing shared-memory staging and BF16 conversion. The same
scratch arena holds both projections' temporary buffers for up
to 64 rows if it has room. Both candidates use the existing fused
norms and KV RoPE kernel. A norms-only leg keeps the two projection
chains separate to identify which change affects the consumer.

The original projection grids have 100 and 64 CTAs, each using
65–87 KiB of dynamic shared memory. At one resident block on each
of 48 SMs, grouping lowers the ideal wave count from five to four.
The projection cost and partial reduction still depend on bandwidth
and staggered CTA arrival, so measure that effect. Removing four
launch boundaries alone suggests roughly 0.08 ms per target pass
across 40 layers, using the typical 0.5 µs interkernel gap. Verify
bitwise outputs and scratch reuse at the real matrix sizes before
measuring C1, C4 and C8 serving. The native build, register and spill
checks, and serving result are pending.

### Indexed input rotation on two Sparks (2026-11-27)

`DGPP_EXL3_INDEXED_ROTATION=1` lets the gate and up input rotations read
the token's hidden row from the existing segment row map. Down still reads
the rotated expert's own intermediate row. For a 4,096-token chunk at
hidden width 5,120, removing the BF16 gather saves a logical staging write
and read of 480 MiB per layer across six routed assignments, or 560 MiB
with the shared row. Across 40 layers, streaming those bytes once at
273 GB/s would take 74–86 ms per rank. Cache hits, indexed access, and
overlap with expert reads determine how much of that time is exposed.

Private TP2 serving used the same executable for both settings
(`7fa3ee82105f4838`, source base `f5695755`, working-tree digest
`f00cb673ad538872`). Each fresh boot processed the same four prompts per
length in the same order, with zero cached prompt tokens. Both ranks used
64 KiB pages with reclaim loaded, a 1,048,576-token KV pool and a 0.5 GiB
prefix arena. Both ranks reported the same 4,751 cold experts, 38,486,016,000
staged bytes and 2,929 promotions across each boot, including calibration.
The single-token outputs matched. Separate GPU fixtures checked bitwise
prefill outputs on routed and shared segments and through eviction.

| Approximate prompt length | Gather, median prefill | Indexed, median prefill | Indexed time saved on each matched prompt |
| --- | ---: | ---: | --- |
| 2K | 2.176 s | 2.162 s | −15, 19, 10, 49 ms |
| 8K | 5.607 s | 5.512 s | 58, 70, 121, 162 ms |

The four 8K comparisons favor indexed rotation. The gather boot ran first,
so boot order remains a source of uncertainty. These diagnostic rows use
one request at a time and the knob defaults off.

### Two-rank verification width and storage (2026-11-27)

A private EXL3 TP2 diagnostic compared the deployed adaptive five-position
configuration with lookup extension against fixed depth two with lookup off.
Both used executable `2cdf1205bd506676`, the private memory layout above,
and the same greedy prompts and 128-token limit within each concurrency.
Each cell repeated three times in the same order on each fresh boot. The
three repetitions had identical completions between settings. The corpus
draws different prompts at different widths, so each comparison is within
a column. The short prompts had zero prefix hits.

| Workload and setting | C1 engine decode tok/s | C4 | C8 |
| --- | ---: | ---: | ---: |
| Prose, adaptive and lookup | 41.9 | 62.8 | 70.9 |
| Prose, fixed two | 45.6 | 83.5 | 94.3 |
| Code, adaptive and lookup | 24.0 | 74.5 | 119.0 |
| Code, fixed two | 22.3 | 80.6 | 118.6 |

At C8 prose, the median pass shortened from 214 to 146 ms, with 1.16
versus 0.91 accepted drafts per request round. Median complete cohort wall
time fell from 14.78 to 11.20 s. First-repetition device reads fell from
20.02 to 12.91 GiB per rank, and third-repetition reads from 7.20 to
3.12 GiB. These read brackets cover the whole requests. On C8 code the
same change reduced pass time from 231 to 165 ms and acceptance from
3.00 to 1.61, with median service wall times of 9.09 and 9.14 s.

A separate two-rank node trace used short prose prompts. With the full
cohort live, rank-zero median target verification took 45, 118 and 180 ms
at C1, C4 and C8. Corresponding draft work took 5, 10 and 15 ms. C4 and
C8 verified 24 and 48 packed rows. During the interior of C8 decode,
53% of elapsed time had exclusively EXL3 expert kernels on the GPU and
20% exclusively attention kernels, with 1.8% kernel-idle time. Rank one
measured 53%, 20% and 1.6%. These exclusive GPU intervals count
overlapping kernels of the same category once. The compressed-source
attention grid at 48 rows launched 32 key splits, averaging 894 µs on
rank zero. At four rows the same 32-split kernel averaged 52 µs.

Matching CUDA graph launch correlation IDs to their nodes separates the
target and first draft graphs in that trace. The target's median
`cudaGraphLaunch` call took 1.10–1.63 ms across ranks and widths,
while the first target kernel started 2–6 µs after call entry.
Any remaining launch-related critical-path cost would have to come
from work waiting later in the graph or on the host. Within the
target graph spans, each rank was GPU-idle for 0.58–1.11% of the time.
At C8, expert projections and attention/selection respectively
occupied about 55% and 22% of the time with no other category active.

The handoff from the first draft graph's last kernel to the next
target graph took a median 0.56–0.58 ms at C1, 2.71–2.76 ms at C4
and 5.30–5.31 ms at C8. At C8, Markov and confidence kernels were
active for 3.96–4.01 ms of that interval, and 0.80–0.89 ms had no
GPU work. These figures cover five full-width C8 transitions per
rank in the older trace. They motivate computing the position's
confidence before reading the Markov coefficients, so an already
rejected prediction can take the inactive path without an extra
GPU-to-CPU synchronization. The ordinary confidence and token
selection must still agree across ranks.

The singleton cold-expert experiment (`DGPP_EXL3_SINGLE_SLOT=1`) retained
the original logical output slot and shortened the ready wave to one slot
when exactly one assignment needed the completed expert. On binary
`85aa1c3e9b26`, all 78 greedy completions matched. Across the six
workload/concurrency cells the median engine rates changed by −0.7% to
+0.7%. Both settings completed the four tool calls and their follow-up
answers correctly, in 27.64 s with the switch off and 27.68 s with it on.
Three repeats per cell leave the sign of a sub-percent benefit unresolved.
The switch remains opt-in.

With `DGPP_CSA2_WIDE_DECODE_SPLITS=8`, verification batches of at least
16 rows use eight compressed-source key splits. In a 41-row FP4 fixture
alternating short and full 512-key lists, the same kernel took 593–596 µs
at 32 splits and 140 µs at eight. The BF16 output comparison passed the
fixture's numerical tolerances. On the serving workload, median C8
prose/code pass times fell from 214/230 to 195/199 ms. Engine throughput
rose from 70.8/119.5 to 76.8/124.7 tok/s. C4 prose rose from 62.8 to
67.0 tok/s, while C4 code fell from 74.3 to 71.0. Splitting changes BF16 probability scaling and the
softmax reduction order. Only 15 of 72 C4/C8 transcripts matched across
three repeats. Both versions correctly completed all four tool calls and
follow-ups in 27.64 s. These tests establish mixed throughput and limited
tool correctness. General model quality with eight splits is still open.

### Speculation-off control

The completed speculation-off run used the deployed comparison binary
`2cdf1205bd50`, matched all 78 greedy completions, and had matching TP2
operation streams and zero swap at both boundaries of all 18 cells.
Medians below are for the same prompts as the adaptive and fixed-two
comparisons above.

| Workload | C1 engine decode tok/s | C4 | C8 |
| --- | ---: | ---: | ---: |
| Prose, speculation off | 35.4 | 81.9 | 103.8 |
| Code, speculation off | 17.1 | 60.2 | 86.4 |

C8 prose finished in 10.22 s with speculation off, 11.20 s at fixed
depth two and 14.78 s with adaptive depth and lookup. C8 code took
12.32, 9.14 and 9.09 s respectively. The four concurrent tool
conversations completed correctly with speculation off in 30.05 s,
including 25.21 s of prefill. The adaptive and fixed-two tool runs took
27.64 and 28.46 s on the same workload.

### Cap batched neural drafts while keeping C1 adaptation and lookup

`DGPP_DSV41_BATCH_DRAFT_DEPTH=2` limits batched neural redrafting to two
positions. The C1 confidence path and history lookup remain available.
The private same-binary comparison (`3d885d2e0772`) retained all 78
greedy transcripts. Each cell below is the median of three repeats.

| Workload | C1 control → cap | C4 control → cap | C8 control → cap |
| --- | ---: | ---: | ---: |
| Prose, engine decode tok/s | 42.0 → 41.8 | 62.1 → 82.6 | 70.4 → 94.9 |
| Code, engine decode tok/s | 24.5 → 26.3 | 74.0 → 79.4 | 119.3 → 118.4 |

C1 code had identical acceptance and used the original C1 depth in both
boots. The candidate's C1 code cohort followed a different C8 prose
expert access sequence, which left a different set resident. Second-repeat
C1 code read 18.94 versus 16.43 GiB per rank. The throughput difference
there includes the carryover in cache placement.

Across the three C8 control repeats, positions four and five
contributed 132 accepted tokens across 1,437 prose request rounds
and 621 across 777 code request rounds. That is 0.09 versus 0.80
accepted tokens per request round from those positions. Position five
was proposed in 96 prose rounds and 360 code rounds, and accepted in
36 and 258 respectively. These counters include lookup when used.
The difference supports retaining deep drafts selectively within
the same batch. It does not measure how those positions would have
performed in rounds where they were skipped.

All four tool conversations passed both settings. Service time was
27.72 s at the reference depth and 28.49 s with the cap, with prefill
totals of 25.27 and 25.28 s. In the staggered-arrival fixture, four
short decoders received four additional readers after all four streams
had emitted four updates. All eight transcripts matched. Service time
was 31.39 and 30.65 s, with 19.64 and 19.49 s in prefill. The client
issued the long requests 1.11 and 0.73 s after starting, respectively.
The staggered workload has one observation per setting.

Two other scheduling settings kept all eight staggered outputs. The
two-second decode-gap target with a 1,024-token initial chunk gave the
smoothest incumbents, with a 1.79 s worst gap. The scheduler entered
the new reader cohort at 512 instead of 1,024 tokens per reader per
tick, and prefill time increased from 19.64 to 26.07 s. Ordinary mixed
prefill and decode used
65 decode steps against the reference's 56 for the same 1,024 output
tokens. It also spent more time in prefill. These are single
staggered runs with the same binary and prompt corpus.

| Scheduling | Cohort wall time | Median new-reader TTFT | Longest incumbent output gap |
| --- | ---: | ---: | ---: |
| Reference | 31.39 s | 20.31 s | 3.59 s |
| Two-second gap target | 38.26 s | 22.32 s | 1.79 s |
| Mixed prefill and decode | 34.58 s | 21.13 s | 3.85 s |

The mixed tool replay stopped at the harness's pure-step assertion.
The staggered run verifies the generated texts. Tool correctness and
separate decode throughput under mixed execution are unmeasured.

Increasing `prefill_first_quanta` from 1 to 16 on the same binary let
readers advance for longer while fewer than eight requests could decode.
All eight staggered transcripts matched. Across the two runs, completion
took 31.39 and 31.45 s respectively. Median time to first token for
the new readers fell from 20.31 to 19.25 s after arrival. The longest
output-update gap for the four already-decoding streams rose from
3.59 to 19.36 s. This is one matched staggered workload, with 27,470 prompt
tokens and 1,024 total output tokens in each run.

The reversed boot order confirmed the indexed-rotation result on the
same executable and prompts. Median 8K prefill was 5.650 s with the
gather and 5.547 s indexed. All eight 8K comparisons across the two boot
orders favored indexing, with the same one-token completions and exact
expert-read counts. At 2K, the reversed order gave 2.200 versus 2.158 s.
Combined, seven of eight 2K comparisons favored indexing.

### Two-rank 33K prefill trace

A separate node trace ran one 33,375-token prompt with zero cached
tokens, after two 8K prefill probes. Instrumented engine prefill took
23.94 s. The 4,096-row forward used indexed rotation. On rank zero,
expert contractions occupied 5.83 s, EXL3 input and intermediate
rotations 1.87 s, dense EXL3 GEMV 3.30 s, and listed attention 2.65 s.
These kernel sums can overlap work on other streams. The three GPU
segment-routing kernels occupied just 17 ms across the request, so
eliminating those launches has a small upper bound on this workload.

Each rank issued roughly 951,000 short-lived-worker preads and 5,652
persistent expert-worker preads during the request. With no GPU kernel
running, Engram reads alone were in flight for 3.24 s on rank zero and
3.41 s on rank one. The classification uses the 16-worker Engram
threads created per gather and the eight persistent expert workers.
The two readers often overlap GPU execution and each other. This
profile localizes the wait and motivates testing rank-local scale
residency. Kernel idle time alone does not assign every interval to an
immediately dependent operation.

During those Engram-only intervals, the time-weighted numbers of
outstanding `pread` calls were 14.79 and 14.99 out of 16 workers.
At least 12 reads were outstanding for 93.0% and 94.9% of the
intervals on the two ranks. Individual Engram reads had median
latencies of 107 and 109 µs and 95th percentiles of 292 and 297 µs.
The intervals with fewer than 12 outstanding reads totaled 228 and
173 ms, respectively. Reducing the number of blocks read therefore
has more headroom here than shortening the low-concurrency tail.
These are traced syscall durations and counts, which include host
overhead and do not measure the NVMe device's queue depth directly.

The same capture shows 353 and 341 ms where each respective rank
had no traced GPU kernel, device copy, memset or `pread` in flight,
against the 23.97 s request window. About 207 ms per rank were after
the host API call for the next GPU operation had returned. This
includes queueing and dependency waits. The trace lacked CPU
context-switch data, so the rest cannot be assigned to runnable host
work. Across all projection shapes, about 150 ms per rank fell at
the handoffs between EXL3 row rotation and the dense projection.
The 8 × 12 output projection alone had 21,040 launches per rank,
with approximately 95–97 ms of adjacent kernel-only gaps around
its rotation and projection. The row-tiling experiment addresses
that launch sequence as well as the projection itself.

Two isolated gaps of about 26 ms had different peer activity.
When rank one was quiet before a collective, rank zero already had
the collective kernel running. When rank zero was quiet before
segment counting, rank one was still rotating and projecting
routed experts. These are local gaps on the older prefilling path.
The paired timeline does not establish that either gap was spent
waiting on the SSD or moving activation bytes between ranks.

### Engram scale residency and packed reads

The rank-local scale trial loaded 2.86 GiB per Spark. The prediction
from the periods where Engram reads ran by themselves was 1–2 s less
exposed time on a 33K prompt. The same-binary TP2 comparison
(`478b8376dd84`) reduced median prefill from 6.372 to 5.500 s at 8K
and from 22.949 to 19.459 s at 32K. All six pairs improved. The
completions, prompt-cache misses, Engram row-cache hits and misses,
and cold expert reads and promotions matched. Both ranks were at
zero swap at both boundaries of each run and agreed on the operation
stream. Available memory after the probes was 5.99/6.11 GiB with
resident scales, against 8.84/8.99 GiB without them.

Rank zero issued 4,175,468 versus 2,122,679 Engram block reads across
the probes, a 49.2% reduction. Rank one was within 0.04% of both counts.
The 3.49 s long-prompt improvement exceeds the prediction based on
Engram-only intervals. A new trace needs to check how the smaller
read workload changes the tail of gather, the next consumer and its
overlap with compute and expert I/O.

The packed alternative stores 30 complete 136-byte MXFP4 rows per
4 KiB block on each rank's SSD. It removes scale reads and cross-block
payload reads while holding the same row cache in RAM. The predicted
trade is about 49 GiB additional local disk per Spark for the scale
trial's 2.86 GiB of RAM back. Exact row fixtures cover tail blocks,
reordered requests, gaps between rank ranges and source identity
changes. Compare packed rows, resident scales and the original
split-plane reader on the same serving binary.

### Keep 32 attention splits and bypass empty groups

The smaller eight-split launch changed attention arithmetic. The
32-split candidate skips staging and tickets for empty groups with the
existing grouping and reduction order. The prediction was a modest C8
saving from removing empty shared-memory traffic and synchronization.
The GPU fixture produced identical FP32 bytes for both sparse and full
512-key lists.

In the private same-binary TP2 comparison (`25c3cdc51422`), all 78
greedy transcripts matched, the rank operation streams matched within
each run, and all 18 cells in each boot had zero cached prompt tokens and
zero swap at both boundaries.

| Workload | C1 engine decode tok/s | C4 | C8 |
| --- | ---: | ---: | ---: |
| Prose, reference → trim | 41.98 → 41.97 | 62.68 → 63.28 | 70.74 → 72.42 |
| Code, reference → trim | 24.39 → 23.87 | 73.74 → 74.29 | 118.46 → 121.38 |

C8 prose took 67 steps at each setting in all three repeats, with nearly
identical physical read bytes. Its median step time fell from 214.37 to
209.39 ms and all three repeats improved. C8 code completed faster in
all three repeats. One repeat used 37 steps instead of 38, so the
throughput difference includes scheduling variation. The C1 code
comparison favored the reference. A runner error cut the candidate tool
replay after the decode matrix. The candidate remains opt-in pending
tool replay and a repeat boot in reverse order.

### Compact routed prefill grids

The 33K profile showed a 4,096-row rotation taking 11.05 ms with a
`20180 × 317` grid. Every segment inherited the largest segment's
row bound, including segments whose blocks immediately exited. The
candidate builds a 64-row tile list for a routed wave and reuses it for
both rotations and all three projections. The example above launches
at most `320 × 701` blocks with all 24,576 routed assignments in that wave.
It only pays for the list when the rectangular grid has at least twice
the compact capacity. The shared expert retains its original geometry.

The prediction is a 0.8–1.4 s saving on a 33K request if the removed blocks
account for most routed rotation time and both ranks reach the fold
sooner. The skewed-segment GPU fixture passed bitwise parity for indexed
rotation and the BF16 and FP32 projections.

The same-binary TP2 probe (`773ae2364868`) with indexed rotation enabled
matched all six one-token outputs, zero cached input tokens, rank
operation streams and expert staging and promotion counts on each rank.
Both ranks held zero swap at the prefill probe boundaries.

| Prompt target | Median cold prefill | Paired savings |
| --- | ---: | ---: |
| 8K | 6.412 → 6.214 s | 1.57%, 3.09%, 5.67% |
| 32K | 23.024 → 21.862 s | 4.12%, 5.79%, 4.27% |

The 1.162 s median improvement at 32K is within the predicted range.
The compact run followed the control. The variation among repeated 8K
probes is why the exact effect should be confirmed in reverse order.

The separate activation candidate fuses routed SwiGLU into the compact
down rotation while preserving both BF16 roundings. The GPU fixture
matched the rotated inputs and FP32 down output bitwise. Its prediction
is another 0.3–0.7 s if the eliminated segmented kernel outweighs the
extra work in the rotation. The SM121a compiler used 31 registers
without spills for the fused rotation and 34 without spills for separate
rotation. An attempted serving pair ran the previous binary and is
excluded from the comparison.

### Resident verification with two CTAs per SM

In the C8 interior trace, the 16-row EXL3 gate/up and down variants
reserved roughly 98–100 KiB of dynamic shared memory each. One CTA fit
per SM, and the combined time of all expert projection variants was
569 ms in the 1,093 ms interior. The candidate caps the 16-row ring at
four stages for 3/4-bit and three for 6-bit, using at most 50,176 bytes
per CTA. The compiler used 64 registers for gate/up and 48 for down,
with zero spills in both versions. This allows two 256-thread CTAs per
SM. The candidate applies to resident waves with at least 16 target
rows. Narrow verification, the 64-row run kernel and SSD-ready waves
keep their existing rings. If the short-run projection improves by
4–8%, the prediction is about 3–7 ms off a C8 target pass. This is an
occupancy and latency-hiding test. The deeper ring may still make
better use of available bandwidth.

A single-Spark CUDA graph replay used synthetic routes and the TP2
projection dimensions of 5,120 hidden channels and 1,152 local
intermediate channels. The 3/6 and 4/6-bit kernel outputs matched
bit for bit. Nsight isolated the gain to the 16-row down kernel.
At 48 rows, its median kernel time improved by 7.5–20.9% for 3-bit
and 2.5–13.5% for 4-bit weights over three route populations. Shortening
the gate/up ring did not reproduce those gains. The serving candidate
therefore uses the two-CTA ring for the resident down projection.
Across the six wide 48-row replay cells, the complete expert chain
saved 2.0–5.5% for 3-bit weights and 0–3.5% for 4-bit weights, with
identical outputs. These replays omit fabric, SSD and target scheduling.

### Reuse Markov head coefficients across two requests

The C8 trace attributed 30.5 ms to 30 rank-zero Markov bias launches.
The packed vocabulary order can let one CTA use each head coefficient
for two requests with separate FP32 accumulators in the original order.
The predicted saving is 0.3–0.6 ms per C8 Markov invocation if the two
groups sustain similar read and compute efficiency. Compare the deployed
alternating row-major traversal, alternating packed traversal and then
alternating packed pairs on the same binary to distinguish the layout
gain from coefficient reuse. The packed modes reserve one extra
rank-local view of the Markov head.

A single-Spark graph replay covered the checkpoint's 64,640 vocabulary
entries per rank and 256 Markov coefficients. At eight requests, the
deployed alternating row-major traversal took 0.97–1.07 ms, packed
single-request blocks 0.68–0.76 ms, and packed request pairs 0.386–0.390 ms.
All logits and block maxima matched bitwise. At one request, packed
single-request blocks took 0.103–0.112 ms versus 0.127–0.142 ms for
the deployed traversal. A TP2 comparison tests how much of this saving
reaches draft and target scheduling.

### The same eight requests at C1, C4 and C8

The expert-I/O control used four prose and four code prompts. Each
width completed all eight prompts once per repeat, with rotated
width order, zero cached inputs and zero swap on both ranks. The
median is over three repeats. CPU process read bytes include prefill.

| Concurrency | Engine decode tok/s | Cohort wall time | Read GiB per rank |
| --- | ---: | ---: | ---: |
| C1 | 43.99 | 19.12 s | 8.11 |
| C4 | 61.92 | 13.36 s | 9.60 |
| C8 | 79.58 | 10.27 s | 10.41 |

On this corpus, C8 finishes in 54% of the serial wall time. It reads
28% more storage bytes than serial. The serial requests run in a
different expert-cache order than the grouped cohorts, so the read
comparison includes the placement-policy response to each width.

The newer graph-cache opening control ran C1 first. The first C1
cohort read 20.21 GiB per rank, and the same requests at C1 in the
second and third rounds read 2.57 and 2.55 GiB. All 72 greedy
outputs matched across rounds and widths. In that run the width
medians were 2.57 GiB at C1, 1.76 at C4 and 1.68 at C8. An
earlier adaptive run with a different warmup and configuration
had 7.29, 6.43 and 7.61 GiB, respectively. These comparisons have
different expert-cache histories and do not establish how read
volume scales with concurrency from the same initial state.

The width-isolated test uses a fresh boot per width, with forward
and reverse boot order. Each boot serves the same eight prompts
three times with the same width and zero cached prompt tokens.
The first round measures seeded placement before workload warming.
The next two show within-width reuse. Report both ranks' process
read bytes for the whole cohort, engine prefill seconds, engine
decode throughput, accepted work and completion wall time.

The forward and reverse sequences on `8776136aba26` matched all
144 outputs, with zero cached prompt tokens, matching rank
operation streams and zero swap. Each table cell is the median
of the corresponding round in the two boot sequences.
The opening round starts with the prepared resident placement.

| First cohort | C1 | C4 | C8 |
| --- | ---: | ---: | ---: |
| Engine decode tok/s | 38.87 | 63.72 | 84.00 |
| Engine prefill | 2.41 s | 1.62 s | 1.64 s |
| Cohort wall time | 22.15 s | 13.60 s | 10.72 s |
| Process reads per rank | 20.21 GiB | 17.71 GiB | 16.85 GiB |

By round three, engine decode reached 50.23 / 81.46 / 105.39
tok/s while cohort wall time fell to 16.74 / 10.14 / 7.88 s.
Per-rank reads fell to 1.84 / 1.52 / 1.22 GiB. Prompt prefix
hits remained zero, so these later rounds warm the expert
placement and other caches without skipping prompt evaluation.

The three rounds at each width emitted the same decode token
count. Decode visited 578,007 / 449,757 / 352,481 distinct
experts summed across layer calls in the forward sequence,
while the miss fraction per
visit rose from 0.436% to 0.500% and 0.582%. The drop in visits
outweighed the higher miss probability. Rank-local expert
payload read during decode fell from 19.21 to 17.07 and
15.55 GiB across the full three-round runs. A C8 pass still
had more miss-bearing layers on average (8.30 versus 2.51 at
C1). It completed the work in 144 passes versus 849 at C1.
The reverse sequence reproduced the payload totals within
0.01 GiB per rank. Cold C8 read about 17% less from the SSD
for the same completed requests than C1.

On the two read-fill-off controls (`d715d49b9c33`), the same
eight mixed prompts averaged 3.10 live requests per decode pass
at C4 and 6.13 at C8. Both emitted 2.59 tokens per live request
per pass. In the middle repeat, C4 and C8 took about 104 and
159 ms per pass and reached 76.8 and 99.4 engine tok/s. At both
widths, about 31–32% of the delivery interval after all requests
received a first token came after the first request finished.
The rest of the cohort still made useful progress in that
interval. Live requests per pass measures scheduler occupancy,
while actual verification width also includes proposals.

Compare two batches of the same prompts at each width, first
with prose and code interleaved, then with a homogeneous batch
for each class, then interleaved again. This tests whether
grouping by output behavior saves enough partial-width passes
to outweigh differences in expert reuse and prefill. Shorter
tails could recover part of the roughly 2.4–3.0 s after the
first request finished in the interleaved control. The test
uses known prompt classes and equal output limits. Report engine
decode time, traffic, per-pass occupancy and yield, prefill,
and completed cohort wall time before considering any change
to online request selection.

The matched layout bracket on `d715d49b9c33` kept all 72
outputs across C4 and C8. Prefix hits and rank swap were zero.
Both ranks used the same executable and had identical
operation streams within each leg. Medians are in
interleaved, grouped, interleaved order.

| Metric | C4 | C8 |
| --- | ---: | ---: |
| Engine decode, tok/s | 79.86 / 90.78 / 79.57 | 97.70 / 109.38 / 97.74 |
| Live requests per pass | 3.10 / 3.77 / 3.10 | 5.79 / 7.05 / 5.79 |
| Engine decode, s | 9.517 / 8.372 / 9.551 | 15.557 / 13.896 / 15.552 |
| Engine prefill, s | 0.762 / 0.805 / 0.764 | 1.334 / 1.279 / 1.229 |
| Whole-cohort wall, s | 10.335 / 9.234 / 10.374 | 16.960 / 15.247 / 16.834 |
| Sum of both batches' completion tails, s | 2.771 / 0.927 / 2.816 | 5.276 / 1.798 / 5.269 |
| Process reads per rank, GiB | 3.224 / 2.723 / 3.224 | 13.876 / 14.090 / 13.857 |

Grouped C8 cut whole-cohort time by 1.31–2.24 s in every
pair. Decode passes took 10.6–13.0 ms longer, and emitted
tokens per live request stayed at 2.60. Better occupancy
reduced total decode time. Across the whole experiment, per
rank the target expert payload was 62.72 / 61.78 / 62.79 GiB
and the prefill expert payload was 9.38 / 11.23 / 9.34 GiB.
The grouped run had more target layers with misses and fewer
target reads. The process-read totals during cohorts were
69.82 / 70.73 / 69.85 GiB per rank.

Grouping by known prompt class changes the client dispatch
order. Assuming both batches are available at the first
dispatch, C8 median time to first token for code was
4.66 / 9.38 / 4.62 s. The grouped order put prose first
in two of the three repeats. This is evidence that keeping
more streams active improves aggregate completion, with a
latency cost for the delayed class. The rolling-refill test
uses the original request order and checks whether starting
new work as streams finish recovers some of the same benefit.

### Refill decode slots as requests finish

The mixed C4 and C8 cohorts spent roughly 2.4–3.0 seconds
between the first and last completion. Compare the usual
client barrier with a client that offers a queued request
as soon as another stream completes. Both arms serve the
same 16 distinct prose and code prompts, in the same
offered order, with 48- and 96-token output limits. Each
enforces the same C1, C4 or C8 in-flight bound and uses the
same server scheduler and weights. C1 is a control because
both client policies submit serially.

Refilling can recover part of the first cohort's partial
width interval, but starting additional prefills can slow
incumbent streams and change expert reuse. Test three
repeats with rotating width order and an opening and closing
barrier control. Keep engine prefill, engine decode,
whole-cohort time, queue-to-first-token and completion
latency separate. Check whether decode occupancy rises
without excessive I/O or longer gaps in incumbent streams.
This client experiment includes the delay before a
replacement reaches the server. It tests whether sustained
admission is worth optimizing inside the scheduler.

The barrier/rolling/barrier comparison used binary
`d715d49b9c33` from `f5695755` with the recorded changes.
All 144 completions per arm matched exactly. Each cohort
computed the same 470 prompt tokens with zero prefix hits.
Both ranks verified the executable, zero swap and matching
operation streams. The median of three repeats at each width
was:

| Concurrency | Engine decode tok/s | Engine prefill s | 16-request completion s |
| --- | ---: | ---: | ---: |
| C1 | 47.27 / 47.35 / 47.31 | 2.67 / 2.68 / 2.71 | 27.05 / 27.04 / 27.02 |
| C4 | 70.64 / 79.92 / 70.77 | 1.41 / 2.31 / 1.41 | 17.57 / 16.50 / 17.54 |
| C8 | 92.08 / 96.35 / 91.77 | 1.09 / 1.72 / 1.19 | 13.48 / 13.62 / 13.65 |

C4 saved 0.84–1.20 s of completion time in every paired
comparison with either control. The median number of
decode passes fell from 174 to 122, while live rows per
pass increased from 2.46 to 3.52. Output tokens per active
row stayed near 2.65. Prefill groups went from 4 to 13.
The longest incumbent update gap increased in every repeat
and the 90th-percentile completion time fell by 0.97–1.32 s.

C8 decode saved 0.54–0.70 s per cohort. Prefill added
0.53–0.75 s as the median number of groups went from two
or three to eight. Total completion changes ranged from
0.12 s saved to 0.21 s added. Rank-local process reads
fell by 0.19–0.49 GiB in each matched repeat. Median
first-token time from cohort start improved from 3.89–3.91
to 1.95 s, while the 90th percentile rose from 7.21–7.23
to 8.53 s. The longest incumbent update gap also increased.
This short-prompt workload supports rolling refill at C4
when optimizing completion time. At C8, decide based on
the latency distribution and cost of splitting prefill.

The scheduler log accounts for the prefill time to within
3.6 ms per phase. On the C8 rolling arm, one-request
prefill groups took a median 162.5 ms and two-request
groups 244.5 ms. These are medians over different request
mixes. They put the potential saving from merging two
single-request prefills around 80 ms per pair, before
the added wait or any change in expert reuse. Compare
immediate refill against waiting for two free slots or up
to 200 ms after the first becomes free, then repeat the
immediate control. The deadline is long enough to test
some of the observed 180 ms intervals between completions.
Measure actual pairs offered and groups prefilling together.
Two or three successful merges suggest roughly 0.16–0.24 s
less prefill if the median cost applies. Report any loss of
decode occupancy and the net completion time separately.

The 200 ms pairing comparison matched all 144 outputs per
arm, with zero cached prompt tokens, zero swap and identical
operation streams across ranks within each arm. Three repeats
at each width gave these medians, in immediate / paired /
immediate order:

| Concurrency | Engine decode tok/s | Engine prefill s | 16-request completion s |
| --- | ---: | ---: | ---: |
| C1 | 47.27 / 47.09 / 47.20 | 2.69 / 2.67 / 2.67 | 27.11 / 27.19 / 27.08 |
| C4 | 79.75 / 78.61 / 79.76 | 2.28 / 2.21 / 2.27 | 16.56 / 16.65 / 16.55 |
| C8 | 96.27 / 94.92 / 96.35 | 1.83 / 1.71 / 1.73 | 13.67 / 13.63 / 13.61 |

At C4, 25 replacements reached the deadline and eight went
out in pairs. Each cohort saved one prefill group and 46–117 ms
of prefill, then needed three to six extra decode passes with
the same total decode request rows. Faster individual passes
absorbed some of the extra work. The cohort finished 28–284 ms
later than the closing control in all three repeats.

C8 formed two replacement pairs per cohort, but its opening
and closing controls did not always form the same prefill groups.
Pairing added one or two decode passes in every comparison
and saved prefill time in only one of three pairs against the
closing control. All three C8 cohorts also finished later
than that control. The C1 path is identical across arms and
shows background timing variation. Keep immediate refill for
this workload. The longer panel tests the policy against
fixed batches with more decode work between replacements.

The 48- and 96-token cohort also gives a different C1
class comparison from the placement probe. On the opening
immediate-refill run, grouping server output spans by
class gives median cohort rates of 39.56 tok/s for prose
and 58.11 for code. Each class contains eight different
prompts with equally distributed output caps. The span
runs from the first token callback to the last. A separate
eight-prompt opening control measured each request with
engine counters and gave 39.79 tok/s for prose and 57.36
for code. Code emitted 3.39 tokens per pass versus 2.22
for prose, and its median pass took 59.15 ms versus 55.85 ms.
The placement probe covers one C1 prompt per class. Its two
read-free prose repeats and three read-bearing code repeats
produce the opposite ranking. Code emitted 3.34 tokens per
pass versus 2.12 for prose, and its median pass took 96.49 ms
versus 49.99 ms.

For longer decode, compare the barrier and immediate-refill
policies on two distinct panels. Each panel has eight prose
and eight code requests. Within each class, four requests
have a 128-token cap, two have a 384-token cap and two have a
768-token cap. The two panels reverse width order and which
class starts. The comparison brackets rolling refill with
barrier controls on one binary, checks exact outputs and
records actual generated lengths, per-position speculation,
prefill groups and read bytes. Check actual completion
lengths and finish reasons by class and cap. Report decode
time and tokens per pass, mean live requests per pass, and
full-cohort completion separately for each panel. Mean live
requests is a scheduler measure. Kernel tile utilization
requires routed-row or launch geometry from the GPU path.
The separate warm admission bracket repeats the mixed-length
comparison behind a shared 32K cached prefix.

### Batch short-prefill attention output projections across requests

Two-rank traces of read-free short prose prefills accounted for
162, 311 and 479–480 ms at C1, C4 and C8. The profiler windows
match the scheduler's prompt lengths and prefill time. Each
contains one 40-layer pass. The following GPU intervals are
rank-local elapsed time with overlap counted once:

| Interval | C1 ms | C4 ms | C8 ms |
| --- | ---: | ---: | ---: |
| Grouped expert GEMMs | 112.3–112.6 | 166.5–168.5 | 215.1–221.6 |
| Dense EXL3 GEMMs | 15.2–15.3 | 59.2–59.8 | 117.4 |
| Of which `wo_b` | 3.6 | 14.7 | 29.0–29.2 |
| GPU interval idle | 7.6–7.7 | 19.2–20.3 | 33.3–36.0 |

Each prompt adds 40 `wo_b` kernels and 160 `wo_a` kernels.
The grouped expert GEMMs run 240 kernels per cohort at all
three widths. The model calls CSA2 prefill separately per
request span, so the dense projections reread the same
matrix even when attention and expert work share a model
walk. In a separate code trace with storage misses, C8
dense GEMMs still occupied 124–125 ms per rank. That
trace split C8 into two prefill groups.

For short, pure EXL3 prefill groups, retain request-local
attention, compression and ring writes. Write each span's
`wo_a` output at its offset in the existing full-walk
scratch, then run `wo_b` over the packed rows before the
attention fold. Start at up to 256 rows, with mixed
prefill/decode and overlap walks outside this trial.
The six-bit 128-row GEMM can handle the observed 111-row
C4 group in one weight walk and the 203-row C8 group in
two. The current path uses four and eight respectively.
At 273 GB/s, the three or six eliminated reads of the
six-bit 5,120 × 4,096 matrix across 40 layers represent
about 7 or 14 ms of nominal DRAM time per rank. Cache
hits, larger row tiles, and time to the TP fold determine
the realized saving.

On the saved read-free baseline, all 40 attention folds
on each rank followed the final span's `wo_b` on the same
stream, then fed the mHC residual update. The sum from the
first span's attention metadata to that consumer was
24.5–25.1 ms at C1, 94.8–95.1 ms at C4 and
183.9–185.5 ms at C8. At C8 the fold kernels accounted
for 10.7–16.9 ms of that interval across the ranks, and
the sum of the final projection-to-fold gaps was about
0.11 ms on each. Time the treatment through the residual
consumer so peer wait inside the fold is included.

The native probe compares `wo_a` through `wo_b` output
bitwise and times both schedules on the recorded C1, C4
and C8 row shapes plus a ragged group. The serving check
must then measure the time through the attention fold
and next-layer consumer, with the same prompt, cache and
request grouping. The uninstrumented bracket uses the
same binary in all three arms and includes one-token
requests to capture total prefill time without decode.

The probe passed exact BF16 outputs on both Sparks. The
111-row C4 case saved 183–232 µs per layer and the 203-row
C8 case saved 421–447 µs, measured through `wo_b`. Scaling
those intervals over 40 layers predicts 7.3–9.3 ms at C4
and 16.9–17.9 ms at C8 if the savings survive the fold.
C1 used the same launch sequence and was within 0.5 µs.

The same-binary short-prefill comparison (`c37c08757fd0`
from the working tree based on `f5695755`) matched 104
outputs per arm and operation streams between ranks, with
zero prefix hits and zero swap. Median engine times in the
same-shape, read-free, one-token cells were:

| Prompt | Concurrency | Prefill ms, span-local / packed / span-local |
| --- | ---: | ---: |
| Prose | C4 | 299.2 / 290.6 / 299.5 |
| Code | C4 | 369.8 / 364.3 / 370.9 |
| Prose | C8 | 457.0 / 440.0 / 458.0 |
| Code | C8 | 520.8 / 525.9 / 520.1 |

C4 beat both controls in every read-free repeat, by
6.3–9.6 ms for 111-row prose and 2.1–7.5 ms for 162-row
code. For C8 prose, two repeats saved 18.0–20.7 ms, while
another took 646.6 ms versus about 456 ms in both controls
with identical groups and zero reads. Both rank logs show
the longer engine interval. The capture lacks per-kernel
data to identify where that interval grew. The 267-row C8
code groups exceed the cap and use span-local projections
in all arms. Keep packed `wo_b` optional until the C8 tail
is understood. C1 timing stayed within about 2 ms.

The follow-up takes two-rank CUDA traces with span-local,
packed `wo_b`, and both packed, using the same binary and
warm C4/C8 groups. For each phase, it checks the actual
projection launch counts, then measures through the TP fold
and mHC residual update. It also records the longest fold
and the largest GPU idle intervals, with the adjacent kernels
or copies. Compare phases with matched group geometry and
record their read bytes. The trace measures attribution,
while the uninstrumented bracket measures serving latency.

The same C4 and C8 traces also spend 15–16 and 30 ms per
rank in `wo_a`. A separate trial packs the attention
result directly into the existing full-walk output arena.
Each request still attends to its own KV cache and updates
its own ring. After all spans finish, run the four `wo_a`
projections and `wo_b` over the combined rows. This uses
the same split-K order and adds no copy or new arena.
The observed C4 and C8 shapes avoid three and six reads
of each `wo_a` matrix per layer. The FP6 payload represents
about 5.5 and 11.1 ms of nominal DRAM time per rank in
addition to the `wo_b` opportunity. Compare span-local
projections, packed `wo_b` alone, and both packed across
the same activation rows. Both Sparks matched BF16 bytes
in all four fixture shapes. Against packed `wo_b` alone,
packing both saved a further 96 µs per 111-row C4 layer
and 161–165 µs per 203-row C8 layer through `wo_b`.
That predicts about 3.8 and 6.4–6.6 ms more per eligible
40-layer prefill, before the fold and next consumer.

The four serving boots on binary `78903a9a55e8`, based on
`f5695755`, matched all 104 outputs per arm and both rank
operation streams, with zero prefix hits and zero swap.
Read-free, one-token cells with the same group geometry in
all four arms give these median engine prefill times:

| Workload | Matched repeats | Span-local, ms | Packed `wo_b`, ms | Both packed, ms | Span-local repeat, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| C4 prose | 3 | 302.3 | 291.0 | 279.3 | 300.9 |
| C4 code | 3 | 371.6 | 365.3 | 359.4 | 373.8 |
| C8 prose | 2 | 461.2 | 461.9 | 417.3 | 463.6 |
| C8 code | 3 | 527.7 | 525.9 | 526.4 | 527.7 |

Both packed beats both controls in every matched C4 cell
and by 42.2–49.1 ms in the two matched C8 prose cells. The
third C8 prose cohort split into seven plus one and took
538.6 ms, compared with 461.8 and 461.3 ms in the single-group
controls. C8 code is above the cap. The C4 prose gain over
packed `wo_b` alone was 9.9–12.6 ms, above the 3.8 ms
isolated projection prediction. Trace the complete handoff
to account for the difference before picking a default.

The 267-row C8 code group sits just beyond the 256-row cap.
Its eight spans have 25, 26, 26, 28, 37, 39, 43 and 43 rows
in the reconciled trace. Under the 128-row GEMM geometry,
packing all rows cuts the per-projection tile count from
eight to three. The saved rank geometry has four 6-bit
`wo_a` matrices of 1,024 × 4,096 and one 6-bit `wo_b` of
5,120 × 4,096. Five fewer complete visits represent
approximately 142 MB of logical weight payload per layer
or 20.7 ms over 40 layers at 273 GB/s, if each visit went
to DRAM. The estimate excludes scale traffic and says
nothing about reuse or actual kernel bandwidth.

A cross-built fixture checks the exact 267-row shape, the
255/256/257-row transition and two eight-span shapes at
320 and 384 rows. It compares span-local, packed `wo_b`
and both packed through BF16 output, with an opening and
closing control. The native test isolates the projections.
The staged serving bracket uses one executable and limits
of 256, 384 and 256 rows. The larger limit only admits
walks that save a 128-row weight visit and fit the allocated
scratch. The bracket starts only if the native fixture
passes exact BF16 checks and improves the 267-row shape
against both controls on each Spark. Serving then checks
grouping, prefix counts, reads and engine prefill before
considering a change to the default.

The two-rank chunk-budget traces cover 45 encoder walks
above the 256-row cap in six longer cohorts. In every
one, summing the spans' 128-row `wo_b` tile counts gives
the same count as packing the rows. The short terminal
walk removes one weight visit per layer under the existing
cap. Reconstructing the bounded decoder tails using the
treatment's recorded snapshot cuts also finds zero extra
visits to remove above 256 rows.

Packing `wo_a` can still change the long-path dispatch.
For four 1,024-row spans it replaces four 768-row launches
and eight 128-row tails with five 768-row launches and two
tails, per projection. For 640 / 1,152 / 1,152 / 1,024
rows the counts change from three and thirteen to five
and one. These are dispatch counts. The 768-row kernel
uses a different tile and reduction path. The native
comparison holds inputs and K geometry fixed, runs both
settings of the 768-row path, and requires bitwise BF16
parity through `wo_b` before measuring a serving change.

### Use smaller expert tiles for very short prefill groups

The read-free 28-token C1 prefill spent 112.3–112.6 ms
per rank in 240 grouped expert GEMMs. Routed 3-bit and
4-bit projections account for 105.4–105.8 ms, and the
shared 6-bit projections for 6.9–7.0 ms. All use a 64-row
tile. The prefill has one shared row and at most one row
per routed expert per token, so every launch in that
capture fits 32 rows. For C4 and C8, total prefill rows
exceed 32 and the wave's individual longest expert
segment determines eligibility.

The launch can use its existing host bound to select a
32-row rectangular tile for 3-, 4- and 6-bit waves. It
still issues one tile per segment, preserves K order and
keeps the same weight visits. Separate compact lists
retain their 64-row tiling. The smaller form also skips
the second 16-row fragment when empty. The same shared
memory budget allows more windows in flight, which can
help or hurt independently of the reduction in rows.
For the C1 capture, a 10% reduction in the eligible
interval would save about 11 ms before the downstream
fold. The native probe times gate and up through SwiGLU,
down-input rotation and down output. It compares whole
FP32 outputs and uses the same grid and distinct synthetic
packed weights per expert. A 33-row case checks fallback.
The native fixture matched FP32 output bytes on both Sparks,
through the down projection in all seven cases. For 72 experts
over 168 rows with longest run 26, the 32-row chain was
22.4–22.6% faster at 3 bits and 1.2–3.1% faster at 4 bits
against the faster serial control. Shared 6-bit groups of
16–32 rows saved about 22–25%. The 33-row fallback matched
and stayed within 0.24 µs of the controls. These are isolated
chains with generated weights. Serving gains depend on how
often the rectangular waves qualify and on the time through
the dependent fold.

### TP2 trial interrupted by peer loss

At 16:38 UTC on 2026-11-27 the coalesced expert-read trial completed
its short decode matrix and first tool-call round. During the tool
follow-up, rank zero reported RDMA transport retry exhaustion and
rank one stopped responding to SSH and ARP. The last rank-one sample
was 3.8 s before the error, at 8.69 GiB available and zero process
swap. The peer's kernel log was unavailable. This run has no clean
two-rank shutdown comparison and is excluded from serving results.

After stopping the private trials, Spark-1 passed the native fixtures
for packed Engram reads, compact and fused prefill activation,
two-CTA EXL3 decode and paired Markov bias. These establish parity
on the tested fixtures. TP2 serving comparisons for those candidates
and the remaining expert-I/O and draft-policy trials were pending.

Spark-2 returned on a new 64 KiB boot with reclaim unloaded. The
previous boot's journal ended before the transport failure. The
first post-reboot attempt with the original private configuration
reached the listener and failed on the first request, while Spark-2
was still reachable. Its CUDA allocation for the EXL3 gate rotation
workspace failed with zero available host memory. The rank's launch
cgroup recorded zero swap. Spark-2 also reported
`vm.min_free_kbytes=6466432` versus `45506` on Spark-1.

The prepared EXL3 path now sizes its forward workspace to an
explicit pair of busy and idle prefill budgets, with room for the
sliding-window tail and KV alignment. A 2,048-row private template
with a 524,288-token KV pool and 0.125 GiB prefix cache reduced
the memory plan from 108.59 to 105.99 GiB per rank. Post-reboot
performance comparisons use a fresh control with this template.

The smaller template completed a control and a down-only comparison
before Spark-2 reclaim was requested. All 78 greedy transcripts
matched. Both ranks used the same executable (`a625d52f2cb8`) and
passed all 18 no-swap and zero-prefix-hit cell checks in each boot.

| Workload | C1 engine decode tok/s | C4 | C8 |
| --- | ---: | ---: | ---: |
| Prose, reference → two-CTA down | 41.93 → 41.98 | 62.55 → 62.99 | 70.64 → 71.06 |
| Code, reference → two-CTA down | 20.83 → 24.76 | 73.83 → 75.08 | 118.34 → 118.40 |

C8 prose median step time fell from 214.67 to 213.40 ms. C4 code fell
from 185.95 to 182.88 ms. C1 never selects the short ring. Its code
throughput difference with essentially the same bytes read shows
run-to-run variation in external costs. The control and candidate ran
with reclaim loaded on Spark-1 only. Requalify on a fresh baseline
after matching the ranks' memory profiles.

All 18 paired cells also had identical decode step counts and
acceptance counters. C4 code improved by 1.35–3.07 ms per step across
three repeats with identical process read bytes on each rank. C8 code
ranged from 1.71 ms saved to 0.34 ms slower. C1 code also varied by up
to 35.70 ms per step even though the kernel selection and proposal
counts were identical. Storage volume alone cannot account for that
variation. Use a reverse-order serving comparison and a traced
down-to-accumulation handoff to resolve the small C8 effect.

Spark-2's attempted live reclaim activation passed the compatibility
and protected allocation checks, then stopped at the stock UVM
unload because the module was still in use. The guard recorded
failure before releasing any carveout pages. Spark-2 remained
reachable, with the guarded driver and its stock UVM loaded.
The benchmark campaign stopped at the comparison boundary.

After reboot, the guarded retry on Spark-2 released 2,046 MiB and
passed CUDA validation. Both ranks reported the same 64 KiB kernel,
guarded driver and packed UVM, with approximately 125.72 GiB of
physical memory per node. Reclaim boot autostart stayed disabled on
both ranks. The private comparison restarted with the 1,048,576-token
KV pool and 0.5 GiB prefix cache. With indexed rotation enabled,
the unused EXL3 gather allocation is omitted, saving 280 MiB per
rank at 4,096 rows.

The first private control (`253aeddd5aa7`, working tree based on
`f5695755`) completed 18 cells with zero prefix hits, zero swap,
and matching operation streams. Median engine decode throughput
was 41.83 / 62.72 / 70.90 tok/s for prose and
24.49 / 73.86 / 118.39 tok/s for code at C1 / C4 / C8.
The C4 tool replay completed correctly in 27.98 s.
Both C1 prose repeats after the first cell read zero bytes from
storage. Even the third C1 code cell read 14.48 GiB per rank.
Use the former to test kernel changes without SSD waits and the
latter to test changes to cache placement and read scheduling.

On the matched ranks, the down-only two-CTA run preserved all 78
greedy transcripts and the accepted-token counts. Per-step savings
were 1.15–2.18 ms on C4 prose and 0.83–3.69 ms on C8 prose, with
identical read bytes. C4 code was 0.03–1.14 ms slower. C8 code
throughput rose from 118.39 to 119.26 tok/s, with an extra decode
step in two repeats. In the third repeat, both legs executed 37
steps and read the same bytes, with a 4.69 ms saving per step.
The C4 tool replay was correct in both legs (27.98 and 27.61 s).
The two-CTA result varies by workload. Compare it in reverse order
before selecting a deployment default.

The packed Markov layout by itself also preserved all 78
transcripts, acceptance and step counts. Its C8 code steps ranged
from 0.64 ms faster to 0.11 ms slower, with identical process read
bytes in each repeat. C8 prose ranged from 0.74 ms faster to
5.02 ms slower. The C1 code cell varied by up to 29 ms per step
at the same read volume, so byte counts alone do not establish
equivalent SSD wait time. Keep the separate request-pairing leg
to test whether coefficient reuse survives the full decode path.

On top of the packed layout, the paired Markov kernel raised C8
code from 118.33 to 120.12 tok/s. The first two repeats kept the
same steps, proposals, accepted tokens and read bytes, and saved
4.05 and 3.45 ms per step. The third added one decode step. C8
prose was mixed and had slightly different read volumes in two
repeats. All 78 greedy outputs matched. The candidate's C4 tool
replay took 27.55 s versus 27.60 s for the packed layout alone.

The fixed batch neural depth of two preserved all 78 greedy outputs
and completed a correct C4 tool replay. It improved prose engine
decode from 62.72 to 82.97 tok/s at C4 and 70.90 to 94.48 at C8.
Code rose from 73.86 to 79.51 and 118.39 to 119.79 tok/s,
respectively. Fewer accepted predictions added 6–15 decode steps
per cell at those widths, but the shorter passes paid back the
extra steps. The third C8 prose repeat read 4.01 GiB less per
rank. The tool replay took 28.29 versus 27.98 s. C1 used its
existing draft policy.

Batch confidence scheduling kept the prose result and improved code
over both fixed-depth legs. Engine-only rates at C4 / C8 were
82.92 / 94.03 tok/s on prose and 87.61 / 128.91 on code.
All 78 greedy outputs matched the five-position control. Across
three repeats, each eight-request mixed cohort also matched all
outputs. Its median elapsed time at C8 fell from 10.32 to 8.76 s,
with rank-zero process reads down from 10.29 to 7.61 GiB. C4 went
from 12.83 to 11.16 s and 8.40 to 6.42 GiB. C1 elapsed time was
18.74 versus 18.82 s. The C4 tool replay took 27.56 s and passed.
These private trials ran with the same binary, matching rank
operation streams, zero cached prompt tokens and zero swap.

In the row-major Markov kernel, a stopped draft group still stages
its coefficient tile even though the padding token contributes
zero bias. `DGPP_DSV41_MARKOV_SKIP_INACTIVE=1` copies its base logits and computes
the same maximum without touching the coefficient matrix.
At TP2 rank 256, one skipped group avoids addressing about 33 MB
of coefficients. That corresponds to about 0.12 ms of DRAM traffic
if each byte would have come from memory. Cache reuse can reduce
the saving. Compare the adaptive policy with the skip on and off
in a single build, including the unchanged active-group path.

With adaptive speculation on binary `3a0e68216b6d`, the inactive
group skip preserved all 78 outputs and all draft and step counts.
Each C8 prose pass was 0.98–1.17 ms shorter at identical read bytes.
Each C8 code pass was 0.32–2.28 ms longer. C8 mixed cohort median
completion was 8.65 → 8.70 s. C1 also showed timing differences,
although the single-request dispatch uses the same Markov kernel
with either setting. The result supports keeping the current
dispatch for mixed workloads until a trace isolates the active
group cost and a repeat boot confirms the small prose effect.

### Submit the projections of small decode misses together

The coalesced retry finished after reclaim with matching operation
streams, zero swap, and all 78 outputs preserved. Rank zero combined
all 36,118 prefill and decode expert loads into one read per expert.
C1 code passes saved 4.03–4.97 ms, and C4 code passes saved
3.93–5.56 ms with unchanged reads, steps and acceptance. The first
two C8 code repeats saved 3.24 and 3.42 ms per step with the same
work. Uncached C1 prose improved by 4.19 ms per step on its first
repeat. The two read-free repeats varied by 0.06–0.10 ms in the
other direction. C4 tool service time was 27.53 versus 27.98 s.
These results motivate a matched comparison under the adaptive policy.

The independent layer diagnostic on the same baseline binary captured
18,200 layer visits. Both ranks agreed on every layer's pass ID, target
width, load count and byte count. Their layer-duration difference had
a median of 13.5 µs and a 90th percentile of 47.7 µs. These spans include
the TP fold. They can hide differences in individual SSD completion
times.

At the dominant target widths in the two code repeats, rank-zero mean
layer durations were:

| Concurrency | Target rows | Layers with loads | 0 loads | 1 load | 2+ loads |
| --- | ---: | ---: | ---: | ---: | ---: |
| C1 | 4 | 26.2% | 1.13 ms | 3.50 ms | 5.67 ms |
| C4 | 24 | 45.1% | 3.29 ms | 4.24 ms | 6.59 ms |
| C8 | 48 | 41.5% | 4.88 ms | 5.49 ms | 7.24 ms |

One or two loads account for 69%, 69% and 75% of the miss-bearing
layers in those code cells. The smaller single-load penalty at C4/C8
is consistent with more overlap behind the resident wave. Differences
also reflect layer identity and routing. The trace measures the
complete target layer and excludes draft generation and the output
head. The extra timestamp kernels make it a diagnostic of layer
structure. Throughput comparisons use the separate uninstrumented legs.

The first matched control averaged 1.94 expert loads in each
miss-bearing target layer on rank zero. The eight-worker reader
normally assigns one worker per expert, which issues its three
projection reads serially. `DGPP_EXL3_PARALLEL_PROJECTIONS=1` uses up
to six of the existing workers when one or two experts miss.
Each expert becomes executable only after all its projections
have arrived. Prefill and larger waves keep their normal schedule.

The prediction is less exposed time between route publication
and the first ready expert in layers with spare SSD queue capacity.
The benefit can disappear when one contiguous read already keeps
the device busy or when the resident expert wave hides the reads.
The layer trace distinguishes the zero-, one- and multi-load cases
at matched widths. Compare the parallel treatment with the same
adaptive policy, identical read bytes and unchanged outputs, and
keep the coalesced-read trial separate.

On executable `3a0e68216b6d`, the adaptive policy with parallel
projection reads preserved all 78 greedy completions, decode step
counts and acceptance. Code median engine rates rose from
25.77 to 27.05 tok/s at C1, 86.17 to 92.29 at C4, and 127.75 to
131.36 at C8. All nine code repeats shortened the pass. The paired
savings were 6.28–8.41 ms at C1, 8.92–10.02 ms at C4 and
5.09–6.71 ms at C8. Process read volumes matched in eight of
the nine code pairs. The last C8 repeat read 0.016 GiB more per rank.
Both ranks stayed at zero swap and agreed on the operation stream.
All nine mixed cohorts also finished faster at identical per-rank
read volumes and with the same outputs. Median service time went
from 18.80 to 18.08 s at C1, 11.18 to 10.77 s at C4, and 8.65 to
8.36 s at C8. These cohorts measure prefill and queueing as well as
decode.
The fixture also passed with both read modes enabled. In that
configuration, reads go in parallel for one or two decode misses
and coalesce per expert in larger waves and prefill. Measure that
combination separately.

Coalescing alone under the same adaptive policy also improved all
nine code repeats. Pass savings were 4.91–7.23 ms at C1,
6.39–8.58 ms at C4, and 3.49–6.16 ms at C8. Greedy outputs,
acceptance and step counts matched in all 18 cells. Relative to
coalescing, parallel reads saved another 0.34–2.99 ms in the nine
code pairs. Each approach was measured in one boot. The mixed
cohort medians for coalescing were 18.17, 10.90 and 8.43 s at
C1, C4 and C8 respectively, with all outputs again matching.

### Fill idle read workers in decode layers missing three to six experts

Compare each miss-bearing target layer with the median both-rank
hit for the same layer and verification width in the two-rank
diagnostic. For code, the measured excess on rank zero was
23.34 ms/pass at C1, 41.83 at C4 and 25.77 at C8. Across the
two ranks it represented 28.4%, 24.3% and 11.6–11.7% of traced
target-layer time. There were matched hit references for all C4
and C8 misses and 224 of 314 C1 misses. Matching layer and width
controls for part of the compute cost. Different routes still
affect compute and communication, so these are miss-associated
estimates with overlap, rather than direct SSD-wait measurements.

One or two misses accounted for 18.04 ms/pass of this excess at
C1 code. Three to six misses accounted for 19.90 ms/pass at C4
and 12.38 ms/pass at C8, where more resident compute hides a
single miss. On prose the corresponding three-to-six excess was
0.42, 1.15 and 2.48 ms/pass. The existing parallel projection
schedule handles up to two misses. For three to six, the trial
splits one or two experts into projection reads and coalesces
each remaining contiguous expert. Every expert has a read
eligible in the first worker batch. Seven or more misses and
prefill retain the existing schedule. A split expert remains
unavailable until all three reads have completed.

A 10–20% reduction in the affected C4 code excess would save
about 2–4 ms per target pass. More concurrent reads of the
same bytes may speed up the first ready experts or compete for
SSD throughput. The host fixture covers mixed completion order,
read failures, subsequent reuse, exact bytes and coalescing at
widths three through eight. The same-binary serving trial
holds the existing one- and two-miss policy constant and
compares off/on/off at C1, C4 and C8 with mixed cohorts and tools.

The off/on/off bracket on `d715d49b9c33` matched all 78 short
decode transcripts, steps and acceptance counts, all 72 fixed
mixed-cohort outputs, and all eight staggered outputs. Rank
operation streams matched within each leg and both ranks stayed
at zero swap. C4 code medians were 92.67 / 91.69 / 92.13
engine tok/s, and C8 code medians were 133.07 / 132.41 / 133.05.
The paired differences changed sign against the closing control.
C1 code medians were 25.17 / 27.36 / 27.06, with the opening
control accounting for most of the apparent gain. Correct tool
turns took 25.34 / 25.38 / 25.31 seconds and mixed C8 cohorts
took 8.26 / 8.28 / 8.42 seconds. Keep the feature opt-in.

The staging counters give 81,505 / 91,869 / 81,543 expert read
calls per rank across the complete legs. One coalesced load
uses one call, and an uncoalesced load uses three. This is about
12.7% more calls on essentially the same payload. Both drives
cap block requests at 256 KiB, so the multi-MiB reads already
fan out in the kernel. In the C4 code windows, estimated NVMe
reads, mean await and full I/O pressure were similar across
the three legs. Those one-second samples include prefill and
other device reads. They give no evidence that splitting the
read reduced exposed wait at the next expert kernel.

Prioritizing reads beyond the eight-worker batch applies to few
layers in this trace. At the dominant width, nine of 2,080 C4 code
layers had more than eight cold experts, and one of 1,920 C8 code
layers did. Those layers account for 2.07 and 0.23 ms per pass of
miss-associated excess, respectively, including the first eight
reads and any compute differences. No dominant-width C1 or prose
layer exceeded eight. Increasing the worker limit can only recover
part of this excess. Reordering could still move work across the
resident compute window within a batch, depending on readiness.

The same trace lets us screen per-layer residency budgets. At each
concurrency, take the dominant verification width and rank layers
using the first repeat's miss-associated time. Replaying that
ranking on the second code repeat, and then reversing the repeats,
puts 44–57% of C4 excess and 53–62% of C8 excess in the eight
highest-ranked layers out of 40. The eight-layer sets overlap in
five layers at C4 and six at C8. Ranking by miss count instead
captures 44–50% and 55–62%, respectively. The second prose repeat
at the dominant width was read-free at C1 and C4. At C8 only three
of the top eight prose layers recur. Across both repeats, the code
ranking captures 34% and 50% of prose excess at C4 and C8. The best
prose-only rankings in that sample capture 37% and 55%.

This screens where a layer budget could matter. It uses the slower
rank-local layer duration minus that layer's median duration on a
both-rank hit, at the same width. It does not tell us whether adding
slots recovers that excess. EXL3's adaptive residency can change
the expert in a slot, but the prepared image currently fixes the
number of resident slots per layer. A capacity comparison needs
expert IDs and replay at several capacities per layer, including
the misses introduced in donor layers. The code trace identifies
where to measure those curves, including layers with costly misses
in both classes.

The queued diagnostic records the exact routed expert IDs, request
owners and policy timestamps at each EXL3 residency update. Replay
first checks the incumbent's cold-expert count for every event.
Alternate capacities reuse the same policy and change the seed by
at most eight resident slots per layer. The first third of events
chooses which expert IDs seed those slots, the second third chooses
the allocation, and the remaining events score it. Charge slots by
the layer's EXL3 width, and bound both rank-local resident bytes
and the largest cold layer's staging allocation. Report prefill
and decode payload and miss-bearing layer visits separately.
Those counts can select a serving candidate. Actual wall time
still depends on the timing of misses and overlap with compute.

Both rank-local images in the private deployment start with the
same 300-second request window and 12,783 resident experts.
The layer placements range from 268 to 364 experts out of 384,
with a median of 319. Routed trellis payload is 91.993 GiB
resident and 18.750 GiB cold per rank. Layer 31 sets the 0.849 GiB
staging maximum. The replay also compares the current slot counts
with half and double the request window, the existing decode
frequency tie-breaker, and LRU promotion on all demand or decode
demand only. Changing the window or cache policy requires no
change to the resident byte budget.

The exact-route capture on `794d952a1e4d` reconciled the
incumbent's miss count at every event on both ranks. The
decoder-only comparison used two repeats at C1, C4 and C8
for prose and code, followed by the cold prefill cohorts.
Both ranks reproduced the same capacity and policy results.

At the same resident payload, the allocation minimizing
decode bytes reduced held-out decode payload by 25.3% and
miss-bearing decode visits by 17.7%. It increased held-out
prefill payload by 7.7%. The allocation minimizing decode
miss-bearing visits reduced those visits by 17.6% and
decode payload by 21.2%, with 5.7% more prefill payload.
The tuning segment included little cold prefill. A placement
test needs a representative prefill tuning segment before
using either allocation to guide the default.

A second replay brackets both short decode repeats by the
recorded rank-local request windows. It identifies each cold
prefill cohort by its eight request owners and reconciles
33,443 rows at each encoder layer and 1,571 at each bounded
decoder layer. Both ranks give identical curves and reproduce
the incumbent cold-expert counts on every event.

Keep the same resident payload and staging bound, with at
most eight slots moved per layer. Use the first decode repeat
and two prefill widths to choose the layer allocation. Score
the second decode repeat and the remaining prefill width,
rotating the held-out C1, C4 and C8 cohort. The objective gives
normalized decode bytes and decode miss-bearing visits one
weight each, and the mean normalized prefill bytes a third
weight. The second decode repeat reads 11.0–11.1% fewer coded
weight bytes and has 2.5–3.4% fewer miss-bearing layer visits.
The held-out prefill widths read 3.2%, 6.0% and 6.5% fewer
coded weight bytes at C1, C4 and C8. A decode-bytes-only
allocation cuts second-repeat decode bytes by 27.2% while
adding 7.2–9.9% to prefill.

The held-out widths reuse the same eight prompts and the
second decode repeat reuses the same short workload classes.
The replay supports a balanced placement for a new-prompt
test. It does not estimate the time saved by any particular
miss. Record matched per-rank read traffic, cold engine
prefill and decode time before selecting a placement.

The selected serving candidate fits the balanced objective on
the first decode repeat and all three recorded prefill widths.
It replaces 152 initially resident experts with 128 experts
in other layers, for the same total trellis bytes. The largest
cold layer falls from 412 to 388 bit-width units, about
0.85 to 0.80 GiB of rank-local staging. Both rank placement
manifests agree and keep the 300-second request window.
The private comparison uses the same local snapshot in all
three legs. A separate cache directory aliases each original
shard, and only its small placement sidecar changes between
boots. It uses fresh prefill excerpts and the next eight
prompts in each decode class.

The three-arm comparison on binary `4d99be08d22c`, from the
working tree based on `f5695755`, matched all 78 short outputs
and all 24 cold-prefill outputs. The 18 short cells matched
decode steps, rows and per-position proposal and acceptance
counts. All arms had zero prefix hits, no swap and identical
operation streams across the two ranks within each boot.

| Concurrency | Prose decode tok/s, control / balanced / repeat | Code decode tok/s | Cold prefill, s |
| --- | ---: | ---: | ---: |
| C1 | 42.42 / 39.35 / 42.19 | 34.24 / 36.01 / 34.05 | 26.831 / 26.938 / 26.814 |
| C4 | 79.00 / 78.91 / 79.21 | 94.25 / 96.08 / 96.52 | 19.824 / 19.490 / 19.867 |
| C8 | 98.69 / 98.06 / 98.62 | 128.86 / 130.33 / 129.20 | 19.060 / 18.742 / 18.987 |

The cold cohorts each process 33,289 prompt tokens across eight
requests. C4 and C8 use 1.46 and 1.59 GiB less process I/O per
rank and beat both controls in engine and cohort time. Code
process reads across three repeats fell 12.5%, 2.8% and 7.5% at
C1, C4 and C8. Average pass time in each C1 code cell fell
3.49–5.34 ms against both controls. At C8 it fell 0.32–3.70 ms.
C4 code gains were concentrated in the first, most read-heavy
repeat. C1 prose also improved on the read-heavy first repeat,
while one read-free repeat slowed by 3.78–3.99 ms per pass.
The other read-free repeat was essentially unchanged.
The controls reproduced the same phase read counts on each rank.
These results favor balanced placement for read-heavy code
and concurrent prefill. Keep it optional pending a broader
workload mix, especially longer-context decode.

An exact replay of the exported mask on both rank traces reproduced
every original miss count across 20,960 routed events per rank.
The second decode repeat used 11.1% fewer cold expert bytes per
rank and went from 1,140 to 1,111 miss-bearing layer visits.
Across the three prefill cohorts, cold bytes fell 4.3% while
miss-bearing visits rose from 1,127 to 1,145. C1 accounted for
15 of the 18 extra visits. Exposure at those visits determines
how much of the traffic reduction becomes a serving gain.

The incumbent replay observed reuse for 87.5% of bytes copied
by prefill promotions. Another 7.1% were evicted before reuse
and 5.4% were still resident when the trace ended. Reuse here
means a subsequent route requested that promoted copy. Raising
the minimum from one distinct request to three during prefill
reduced promotion bytes about 5%, but increased whole-trace cold
bytes by 2.0% on the incumbent and 1.3% on the balanced mask.
The two-request floor also increased total cold bytes. Keep
the existing promotion threshold.

At fixed per-layer capacities, reseeding two to eight resident
identities per layer saved up to about 3.4 GiB per rank during
setup and replayed work. On the held-out second decode repeat it
saved zero, and on held-out prefill it saved at most 14.8 MiB
with no change in miss-bearing visits. The held-out cases share
prompt material with tuning, so even that screen gives little
reason to deploy a more aggressive seed list.

### Use recent decode frequency to break residency ties

The current policy ranks experts first by distinct requests
in the rolling window. The existing optional tie-breaker
uses decode touches across the last 64 layer visits. A
single touch cannot win a tie. Replaying the same routes
at the same capacity reduced held-out decode misses from
2,014 to 1,659 and miss-bearing decode layers from 1,088
to 986. Held-out prefill misses went from 15,852 to 15,888.
Halving or doubling the request window gave identical counts.
Demand-wide LRU reduced prefill misses to 8,446 and increased
miss-bearing decode layers to 1,328. Decode-only LRU increased
prefill misses to 27,660 while reducing decode misses to 1,562.

| Workload, two repeats | Decode cold experts off → on | Miss-bearing decode layers off → on |
| --- | ---: | ---: |
| C1 prose | 482 → 486 | 403 → 407 |
| C1 code | 337 → 337 | 252 → 254 |
| C4 prose | 677 → 679 | 560 → 573 |
| C4 code | 725 → 689 | 492 → 492 |
| C8 prose | 2,619 → 1,931 | 1,402 → 1,208 |
| C8 code | 1,279 → 1,222 | 732 → 721 |

The C8 prose policy removes about 1.83 miss-bearing layers
per pass over the two repeats. At the previously observed
0.37–0.41 ms for a single-read C8 gate, clearing that many
exposed gates would save roughly 0.7 ms per pass. Which
misses disappear, when their data becomes ready, and the
extra work to maintain the tie-breaker can move that estimate.
The same-binary off/on/off serving bracket keeps cache
placement fixed and turns off tracing. It checks cold prefill,
short C1/C4/C8 decode, tools, mixed and staggered cohorts,
and warm 32K/64K continuations.

The misses removed are concentrated at C8. At that
width the saved gate profile measured a one-read gate
at 0.37–0.41 ms and a two-read gate at 1.48–1.65 ms.
The C8 prose replay changes 100 layers from two misses
to one and 181 from one to zero. Scoring both new and
removed misses against the observed zero-, one- and
two-read gate timings gives a conditional local saving
of 1.72–1.91 ms per pass across the two ranks. This
accounts for 361 of 598 changed layer counts. The higher
miss counts have too few timing samples for that estimate.
It holds the captured timing distributions fixed and
does not establish a serving or peer-collective speedup.

The private TP2 bracket on `794d952a1e4d`, based on
`f5695755` plus the captured build patch, kept identical
short and warm transcripts and cached-token counts. Operation
streams matched within each leg and both ranks stayed at zero
swap. Short-prompt decode medians, in off/on/off order, follow.

| Short workload | C1 engine tok/s | C4 engine tok/s | C8 engine tok/s |
| --- | ---: | ---: | ---: |
| Prose | 29.32 / 33.50 / 29.22 | 74.98 / 78.00 / 75.09 | 92.44 / 94.22 / 92.55 |
| Code | 21.38 / 21.23 / 21.09 | 85.46 / 88.11 / 85.59 | 131.45 / 133.28 / 130.63 |

The candidate cut process read bytes on both ranks in all
18 short cells. Of the 11 cells with identical admission
groups and engine and speculative work across all three
arms, 10 cut pass time against both controls. The three
C1 prose cells saved 5.91–16.33 ms/pass with 1.78–6.56 GiB
less reading per rank. The one matched C8 prose cell saved
2.69 ms/pass, with 2.52 GiB less reading per rank. Treatment
also changed the cache state inherited from prior cohorts.
These results include that carryover.

At 32K warm, C8 prose measured 75.13 / 76.41 / 75.19 tok/s
and C8 code 118.40 / 119.14 / 118.53. At 64K warm, C8
prose measured 76.59 / 77.51 / 76.62 and code 114.59 /
114.32 / 113.61. Fifteen of 17 warm exact-work cells cut
pass time against both controls. Across all 24 warm cells,
seven changed engine work and two changed speculative
work. Warm cell completion varied even when decode saved
time. At 33K, cold prefill medians were 16.854 / 16.804 /
16.805 s, and the six probes per leg had zero prefix hits.

Mixed-cohort wall medians were 18.10 / 18.04 / 18.17 s at
C1, 10.75 / 10.64 / 10.72 s at C4, and 8.35 / 8.22 /
8.30 s at C8. All tool sequences passed in 25.01 / 24.85 /
25.01 s. This supports frequency scoring for miss-bearing
decode. The follow-up fast-accounting trial holds scoring
on and checks the CPU cost separately.

### Age untouched decode frequency scores on demand

The frequency tie-breaker shifted every expert's 64-visit
history on every decode layer, even when the whole route
was resident. Record a touch at its current visit and
apply the elapsed shift when that expert is scored.
A window-length decode gap resets the epoch in one
operation. This lets `DGPP_EXL3_FAST_HIT_ACCOUNTING=1`
skip the full victim scan on a known resident route
while retaining the same promotion order and padding
semantics.

The exact-route host replay ran 20,960 events per rank,
including 19,080 decode layer visits. The original
frequency policy and the two new execution variants
made identical promotion decisions and ended with the
same slot owners. With deferred hit accounting, mean
resident-layer host time was 2.35–2.51 µs versus
4.61–4.86 µs for the old policy. That is about 0.09 ms
of CPU work across 40 entirely resident layers, before
overlap with the target pass. The new representation
with the full scan took 4.90–5.19 µs in this replay.
The host fixture covers the 64-visit boundary, a
wall-clock gap and later admissions. The same-binary
C1/C4/C8 bracket holds the frequency policy enabled
and toggles fast accounting. Serving timing is pending.

### Score only the batched draft positions that can be proposed

With the batch neural depth fixed at two, a C8 draft currently
scores 48 vocabulary rows before the Markov chain needs the first
two per request. `DGPP_DSV41_COMPACT_BATCH_DRAFT_HEAD=1` keeps all
48 rows through the
bidirectional draft layers and packs the leading 16 for the
vocabulary head. The Markov bias and near-maximum rescore use the
new score stride. Confidence keeps its original hidden-row stride.

The full-width C8 vocabulary projection measured about 1.09 ms
per call on both ranks. At 16 rows the EXL3 head can use its
single-tile kernel, while reading the same vocabulary weights.
The hypothesis is a few tenths of a millisecond saved per round
after the hidden-row copy. Compare against the same fixed depth
and Markov layout with full head scoring, with proposal and output
parity checked before attributing any throughput change.

The first compact-head serving leg kept all 78 greedy outputs and the
tool outcomes. Its C8 prose pass times changed by −0.24 to +0.20 ms.
The C8 code repeats changed by −1.33 to +4.17 ms, with proposal
acceptance and step counts differing slightly in two of the repeats.
The closing control also matched all 78 outputs and tool checks.
Relative to that control, compact C1 code added 3.84–18.98 ms
per pass over three read-free repeats with equal acceptance.
Compact C8 code changed by −3.66 to +1.28 ms per pass and
C8 prose added 0.18–1.01 ms per pass. The two full-head legs
themselves differed by 0.22–4.80 ms per C8 code pass. The original
compact path stays opt-in pending the lower-copy retest.

The compact path originally copied the selected hidden rows to the
normalization buffer with a separate device copy. The grouped-prefix
RMSNorm now selects those rows directly while reading the full
draft hidden block. It preserves the rank-local row order,
confidence input and BF16 rounding. At C8 and depth two it
eliminates one 160 KiB device copy before the vocabulary projection.
The CUDA fixture compares all normalized bits against explicit
packing on that geometry.

The grouped-prefix retest on `8776136aba26` passed the bitwise
RMSNorm fixture and the BF16 and EXL3 grammar-candidate fixtures.
All 78 greedy outputs matched each control with zero rank swap and
matching operation streams. For the full-head, grouped compact,
full-head sequence, median C4 prose engine decode was
82.89 / 83.62 / 83.65 tok/s and C8 prose was
97.39 / 97.59 / 97.44 tok/s. The compact C8 prose pass shortened by
0.13–0.95 ms against the opening control and changed by
−0.31 to +0.41 ms against the closing control. Some of the paired
repeat gains coincided with lower storage reads.

C8 code medians were 122.69 / 124.98 / 123.69 tok/s. Compact took
one fewer pass and accepted two fewer proposals in each repeat
against the closing control, while its individual passes took
1.26–2.00 ms longer. The two ordinary C1 code controls differed
by 0.91–12.53 ms per pass with equal acceptance and phase reads.
All three tools completed correctly, in
26.36 / 26.21 / 26.48 seconds. The measured effects straddle the
control variation and depend on the cell. Keep the compact path
opt-in on this evidence.

### wo_a prefill row tiles

The 33K prefill trace spent 1.13 s on the rank-local 8 × 12
EXL3 grid used by wo_a, across 21,040 launches. Each launch uses
12 K splits to fill the GPU for 128 input rows. The splits write
FP32 partials and the last CTA reduces and rotates them. A 20%
saving at this site would remove up to 0.23 s from that prefill,
depending on overlap with adjacent work.

The `DGPP_EXL3_PREFILL_WOA_ROW_TILES=1` candidate moves the parallel dimension to 768
input rows in 64-row tiles. The resulting 96 CTAs each compute
the existing K splits and add their partials in the existing
order in registers. The old partial workspace holds the rotated
rows, with the final short group using the original split path.
The first gate compares all output bits, including strided output
padding and reuse of the split counters, on the served matrix
geometry. The serving comparison measures the full prefill chain
on both ranks.

The fixture matched bitwise and took 0.827, 0.372 and 0.826 ms
for split K, row tiles and split K over 1,665 rows. Applying the
fixture's 55% reduction to the traced 1.13 s would save roughly
0.62 s if the serving mix and overlap allow it.

| Cold engine prefill | Opening control | Row tiles | Closing control |
| --- | ---: | ---: | ---: |
| 8K median | 6.36 s | 6.38 s | 6.30 s |
| 33K median | 22.97 s | 22.52 s | 23.15 s |

The 33K row-tile probes beat both controls on all three matched
prompts, by 0.12–1.51 s. The 8K pairs were mixed. All probe
outputs, prefix-hit counts and read bytes matched. The three runs
used the same executable (`3a0e68216b6d`), both ranks stayed at
zero swap, and operation streams matched within each run.

### Matched-rank compact prefill retest

The compact routed grid reduced median cold 33K prefill from
22.90 to 21.96 s and cold 8K prefill from 6.32 to 6.06 s.
All six paired probes improved, with identical one-token outputs
and identical process read bytes. Both legs used the same binary
with the 4,096-row budget and reclaimed memory active on both
ranks. Both operation streams matched and both ranks stayed at
zero swap. SwiGLU variants and the closing control use the same
probe corpus.

On the control, eight cold one-token requests computed 33,443
prompt tokens at each concurrency. Engine prefill took 24.45 s
at C1, 21.95 s at C4 and 21.24 s at C8. Elapsed completion times
were 24.70, 22.02 and 21.27 s. These cohorts use different names at
each width to force cold prefix lookup while retaining the same
eight excerpts. Each width has one observation in this trial.

Compact SwiGLU launch geometry improved all six matched probes
over compact routed grids alone. At 33K the median went from
21.96 to 21.46 s, with individual savings of 0.24–0.51 s.
At 8K the paired savings ranged from 7 to 144 ms.
Both ranks read exactly the same bytes and emitted identical
one-token outputs. The compact activation kernel still writes BF16
before the down rotation.

Fusing SwiGLU directly into down rotation produced the same
outputs, read bytes and operation streams. Its 33K median was
21.57 s, against 21.46 s for compact SwiGLU. The three paired
differences ranged from 98 ms faster to 107 ms slower. At 8K the
medians were 6.02 and 6.06 s respectively. These observations
leave the serving advantage of fusion unresolved.

### Matched-rank resident Engram scales retest

Keeping 2.86 GiB of rank-local scales per Spark cut median cold 33K
prefill from 22.90 to 19.34 s. The 8K median went from 6.32 to
5.48 s. All six matched probes improved and produced identical
one-token outputs. Rank-zero process reads across those probes
fell from 79.54 to 71.71 GiB. Across the full boot, including the
concurrency cohorts, rank-zero Engram reads fell from 5.83 to
2.97 million blocks. Expert reads and promotions and Engram row
hit and miss counts matched. Both ranks stayed at zero swap and
agreed on the operation stream.

The closing control repeated all six probes within 22 ms of
the opening control. Its 33K median was 22.90 s.

The eight-request cohorts emitted the same outputs at each
width. Engine prefill fell from 24.45 to 22.97 s at C1, 21.95 to
20.83 s at C4, and 21.24 to 20.37 s at C8. Each width ran once
per boot. Widths ran in the same order, so later cohorts could
reuse rows warmed by earlier cohorts.

### Compute only the occupied 16-row tiles of each routed group

Compact routed launches still allocate four 16-row MMA tiles to
every 64-row group. The candidate
`DGPP_EXL3_PREFILL_TRIM_ROW_TILES=1` skips staging and MMA for
wholly empty 16-row tiles. It preserves the original B staging,
MMA order for occupied rows, shared-memory reservation and stores.
The separate `DGPP_EXL3_PREFILL_TILE_STATS=1` probe reports
issued and occupied tiles weighted by the projection geometry,
for resident and cold experts. The estimated savings apply to
the activation staging and MMA work that the counts isolate.
The full prefill trace spent 5.83 s in the grouped expert kernel,
so the serving comparison also checks for slower full tiles.

The separate 33K diagnostic measured 64.4% occupied weighted
subtiles in resident routed waves and 29.1% in cold waves. Both
ranks reported identical counts over 320 layer calls and agreed
on the operation stream at zero swap. This measures whole
16-row subtiles that have any input. A partially filled subtile
still issues the same MMA instructions as a full one.

| Cold engine prefill | Opening control | Trim | Closing control |
| --- | ---: | ---: | ---: |
| 8K median | 6.12 s | 6.39 s | 6.45 s |
| 33K median | 22.15 s | 21.89 s | 21.80 s |

At 33K the trim was slower than the closing control by
0.09–0.64 s across the three paired probes. The same-binary
runs (`3a0e68216b6d`) matched prompt tokens, zero cached tokens,
output, and read bytes. Both ranks stayed at zero swap and
matched operation streams. The candidate stays opt-in.
The next causal check is to time each routed projection through
the next consumer, including the activation rotation after
gate/up and the fold after down. The trim leaves weight loads
and synchronization in the loop and adds a bound check for
each 16-row subtile per K iteration. Serving totals alone
cannot resolve lost overlap or added instruction cost.

The paired Nsight captures on `3a0e68216b6d` measured 25.10 and
41.13 s of engine prefill on the same 33,375-token prompt with
zero prefix hits. The one-token outputs, read counts, rank operation
streams, and zero swap matched. Grouped projection launches totaled
4.823 → 4.872 s on rank zero and 4.828 → 4.906 s on rank one,
with the same 2,469 calls on each rank. For the 4-bit down
projections, the median interval to ordered accumulation grew from
1.07 to 1.56 ms on rank zero and from 0.95 to 1.15 ms on rank one.
The gate/up-to-SwiGLU intervals moved only slightly.

The large wall difference accumulated during Engram gathers.
On rank zero, intervals with Engram reads and no traced GPU work
grew from 3.73 to 20.69 s. On rank one, collective kernels grew
from 1.82 to 20.58 s while its own Engram-only intervals shrank
from 6.67 to 3.66 s. The per-rank read counts matched across the
legs, including 951,165 Engram reads on rank zero and 5,652 expert
reads per rank. Pairing the 20 Engram worker bursts by read count
and launch order puts the two biggest rank-zero increases at
0.62 → 6.05 s and 0.70 → 4.70 s. At those gathers its 95th-percentile
`pread` durations rose from 275–300 µs to 3.81–4.52 ms.

These traces locate the wall regression at rank-zero read readiness and
the resulting peer wait. `pread` wall time includes the kernel and any
host scheduling or instrumentation that extends the call. The longer
of the two bursts overlapped only about 2 ms of recorded profiler TLS
allocation, and the other overlapped 338 ms. The device-level cause
is unresolved. The uninstrumented controls above are the serving
comparison for the tile policy. Later captures also record NVMe
queue, read/write counters, I/O pressure and controller temperature
to distinguish slow service from host delays.

The slowdown affected the reader group. In the two largest rank-zero
bursts, the median worker's cumulative time inside `pread` rose from
0.60 to 4.28 s and from 0.65 to 3.48 s. The last worker finished
0.86 s and 0.64 s after the median worker. Even if every worker had
finished at the median, those waves would still have taken 5.19 s
and 4.06 s, versus 0.62 s and 0.70 s in the opening capture.
Balancing worker tails addresses part of the delay. The larger increase
is common across workers, and syscall wall time alone cannot distinguish
device service from host delays inside the syscall.

ScatterMoE's indexed loads avoid materializing the padded input,
the same boundary already removed by DGPP's indexed rotation.
Its SRAM tiles still have padding. SonicMoE's token rounding
changes which tokens reach each expert. Its quality results cover
models trained with that routing method. [ScatterMoE, p. 4](https://arxiv.org/abs/2403.08245) · [SonicMoE, §§4.1.1 and 5.2](https://arxiv.org/abs/2512.14080)

GC-MoE on SM120 puts MXFP4 weight rows on the M operand, letting
the number of eight-token N atoms vary with the route count.
This suggests a follow-up if the 16-row tail still dominates.
EXL3 would need weight fragments and the output epilogue
rearranged for that orientation, then new parity and timing
checks against its trellis layout. [GC-MoE on SM120, §4.3](https://arxiv.org/abs/2611.16219)

### Use 16-row projections for short prefill expert waves

The observed 29.1% coverage for cold 64-row tiles corresponds
to a weighted mean of 1.16 occupied 16-row subtiles per group.
At least 83.6% of the cold groups, weighted by projection matrix
size, therefore use one subtile. Eligibility for a 16-row launch
depends on the longest expert segment in the entire ready wave.
The reader can deliver several completions together, so the
per-group statistic alone cannot predict how often the path runs.

The trial preserves the current wave boundaries, expert payload
reads, indexed rotation, SwiGLU, and K accumulation order. When
every expert in a 3- or 4-bit noncompact launch fits in 16 rows,
it instantiates a 16-row projection. Compare the eight-stage ring
against a four-stage ring with shared memory for two resident CTAs
per SM. The 64-row compact grid and the 6-bit shared expert keep
their existing path. The reduced tile avoids zero-filled
activation staging and unused MMA fragments without moving
reads, adding launches or splitting experts.

Cold groups account for about 3.0% of the weighted issued
subtiles in the older 33K profile. If all eligible work came
from cold groups and kernel time scaled with the weighted
subtile count, removing three quarters of that work would
save roughly 0.13 s out of 5.83 s of grouped projection time
before overlap. The useful test is the wait from a completed
read through the projection and its next consumer. The shorter
ring may lose latency hiding on waves too small to fill two
CTAs per SM. A separate receipt measures actual wave eligibility
on both ranks. The native fixture compares BF16 and FP32 bits
on the routed matrix dimensions before the serving comparison.

The paired 33,375-token Nsight captures put a separate ceiling on
the dispatch. In the untrimmed capture, grouped projections took
4.823–4.828 s per rank. Compact routed projections accounted for
3.958–3.961 s of that. All routed rectangular launches with a
single 64-row group occupied 193.7–195.3 ms, about 4% of grouped
projection time and under 0.8% of that capture's engine prefill.
That includes launches with 17–64 rows per expert that cannot
take the short path. The trimmed capture gives a similar ceiling
of 193.6–194.1 ms. The grid alone cannot identify the eligible
subset. These are historical profiled workloads, so the retry
still needs the serving measurements and direct wave counts.

The short-tile executable uses 45 registers per thread and no
stack or local memory for either eight-stage or four-stage
variants. Their static shared memory is 1,024 bytes per block.
On GB10, total shared memory per block goes from 84,992 to
43,008 bytes for three-bit and from 101,376 to 51,200 bytes for
four-bit. This permits two blocks instead of one by the
shared-memory limit. The four-bit variant fits exactly.
The shorter ring reduces the number of K windows in flight
even on grids that have only one block per SM.

Of the 1,047 possible one-group rectangular launches in the
untrimmed trace, 348 had at most 48 CTAs and took 23–24 ms
per rank. Another 395 had 49–96 CTAs and took about 57–58 ms
per rank. The first group has no second wave of CTAs to
remove. The second could fit in one wave at two blocks per SM.
Both still include launches wider than 16 rows per expert.

For a larger projection improvement, compact routed gate and up
are the first fusion candidate. Together they ran for 2.44–2.45 s
per rank in the untrimmed capture. Both use 64 registers per thread
and the same compact tile list. A fused variant can use the
existing decode arithmetic to keep the BF16 roundings and write
the rotated down input directly. The current three- and four-bit
64-row kernels use 94,208 and 76,800 bytes of dynamic shared
memory per block, enough for the two 32 KiB FP32 epilogue tiles
after K staging finishes. Fusion doubles the live accumulator
state, so compile and measure the whole gate/up-to-down-input
sequence before extrapolating. Preserve the compact list and deep
K staging in that comparison.

The staged candidate runs the two original K loops consecutively
inside each routed compact CTA. Its epilogue rounds gate, up,
SiLU and SwiGLU as before and writes only the rotated FP16
down input. It removes up to 12 logical bytes of intermediate
traffic per covered row element. At 33,375 tokens, six routes,
576 intermediate columns per expert on average and 40 layers,
the all-routed upper estimate is 55 GB per rank, or 0.20 s of
traffic at 273 GB/s if those bytes reached DRAM. Only compact
waves qualify. L2 reuse and the fused epilogue can move the
actual saving in either direction. The shared expert and
rectangular waves still take their established paths.

The queued CUDA fixture uses both routed bit widths, two
different intermediate slice widths, noncontiguous row offsets
and partial tiles. It compares the exact FP16 input bits at
the down projection and checks that unused rows and columns
stay untouched. The serving bracket checks actual dispatch
on both ranks, six cold probes and C1/C4/C8 cold cohorts.
The first retry stopped before hardware because its test
dispatch no longer applied after the down-rotation replay was
added. The recovered fixture and serving executable
cross-built against the current interfaces, preserving the
compact control's eight-stage ring. Native parity and serving
measurements are pending.

Both 16-row ring variants passed bitwise BF16 and FP32 CUDA
comparison for routed 3- and 4-bit gate and down projections.
The first serving attempt stopped in configuration validation
before either rank started. The retry accepts the three tile
settings and checks the effective mode on both ranks. The four
uninstrumented serving legs used `d3ffc5d8f715` from source base
`f5695755`. All six cold probe outputs and 24 cohort outputs
per leg matched, with zero prefix hits and swap and matching
operation streams. Probe process reads rounded to 67.74 GiB per
rank in each leg, and Engram counters matched exactly by rank.

| Cold engine prefill | Opening | Eight stages | Four stages | Closing |
| --- | ---: | ---: | ---: | ---: |
| 8K median, s | 4.997 | 5.011 | 5.009 | 5.048 |
| 33K median, s | 16.723 | 16.736 | 16.734 | 16.792 |
| C1 eight-request cohort, s | 19.198 | 19.142 | 19.155 | 19.217 |
| C4 eight-request cohort, s | 17.658 | 17.644 | 17.649 | 17.701 |
| C8 eight-request cohort, s | 17.773 | 17.797 | 17.814 | 17.852 |

Both variants were 2–27 ms slower than the opening control
in all 33K pairs and 37–158 ms faster than the closing control.
The variants differed by 2–25 ms on those prompts. C1 and C4
cohort engine time improved against both controls in the single
cohort per width. C8 landed between controls. This bracket
does not resolve a stable advantage for either stage count.
Keep the original dispatch. The separate eligibility leg found
that 87.2–87.4% of weighted cold subtiles qualified, versus 1.29%
of weighted resident subtiles. Combined, eligible waves
accounted for just 2.69% of weighted issued routed subtiles.
High eligibility among cold experts thus covers a small share
of the workload this kernel can change.

The opening, eight-stage and four-stage legs each processed the
same eight one-token requests at C1, C4 and C8. Across those
legs, cold engine prefill was 1,742–1,747, 1,894–1,895 and
1,877–1,882 prompt tok/s respectively. Cohort process reads were
17.20, 12.60 and 11.17 GiB per rank. The lower read volume at
C8 came with a small increase in cohort time versus C4. The C8
readers started within 2 ms on both ranks, with a 512-token
initial share each. The 4,238-token reader finished 118–128 ms
after the others. The same reader lagged by 115–126 ms in its
C4 group. Its prompt crosses position 4,224 and all the others
end before it. A cursor trace can check whether that boundary
caused an extra advance. The scheduler logs establish the finish
skew but do not identify the stopping position.

### Vectorize the prefill mHC stream update

In the matched 33,375-token CUDA captures, the scalar FP32
stream update used 38 registers per thread and took 537–542 ms
per rank. Its 320 calls at 4,096 rows accounted for 525–530 ms.
The main stream's median gap from an update to its next kernel
was about 2–3 µs, so the duration to reduce is inside the
update. Counting the BF16 stream and sublayer data it processes
gives about 228–230 GB/s of logical payload on those large calls.
This omits coefficient traffic and does not measure DRAM bytes.
At 273 GB/s for the same logical payload, the large calls would
be roughly 80 ms shorter in this profile.

The staged candidate processes four adjacent hidden columns per
thread with 8-byte vector loads and stores. At 5,120 columns, it
starts five blocks per row and amortizes the coefficient loads
and address arithmetic. Each column uses the same four mix FMAs,
post term and final BF16 cast. The switch applies to aligned
calls of 256 or more rows, retaining the existing smaller
decode grid. The native fixture passed bitwise output
checks. Its 4,096-row vector runs took 1.71–1.74 ms against
1.67–1.68 ms for scalar. The serving bracket matched all
30 probe and cohort outputs per arm, both executable hashes,
zero swap, rank operation streams and per-rank read counters.
The 32K medians were 16.804, 16.766 and 16.736 s in order.
At 4K per request, C1 was 19.284, 19.256 and 19.218 s, C4
was 17.684, 17.719 and 17.686 s, and C8 was 17.859, 17.825
and 17.791 s. Vectorization did not produce a repeatable win
against both controls. Keep scalar as the default.

### Fuse the prefill mHC collapse with the exact CSA norm

Each rank's matched 33K capture has 328 adjacent
4,096-row mHC finish and CSA RMSNorm pairs. The finishes
take 282–285 ms and their norms take 121–123 ms. The median
gap is 2.27–2.40 µs. The BF16 collapse intermediate accounts
for 27.5 GB of logical stores and loads per rank across
those pairs. If they all reached DRAM, their advertised
bandwidth cost would be 101 ms. This is a scale estimate.
Measured savings also depend on L2 reuse and the cost of
the shared-memory exchange.

The candidate keeps the existing tensor-core coefficient
projection and writes each collapsed BF16 row to 10 KiB
of block shared memory. It calls the same CSA normalization
helper with the original per-thread column order, warp
reduction, two FP32 multiplies and final BF16 cast. It applies
to eligible prefill rows at 256 tokens and above. The native
gate compares exact outputs and coefficients at 256, 337 and
4,096 rows and checks the 4,096-row timing against two
neighboring scalar controls on each Spark. Serving is queued
behind that gate and retains the separately rounded decode
paths.

### Increase capacity of the Engram row cache

The two rank-zero Engram tables hit on about 32% of row lookups
during the six separate compact-prefill probes. The loopback
control that also served the repeated eight-request cohorts hit
on about 47% across the whole boot. Both used 262,144 cache slots
per table. The `DGPP_ENGRAM_ROW_CACHE_LOG2=20` candidate uses
1,048,576 slots per table, with the existing four-way placement
and exact rows. At two 136-byte tables it adds about 0.21 GiB
per rank, included in the startup memory plan.

The prediction is fewer synchronous 4 KiB reads when cold prefixes
contain previously seen n-grams beyond the old row cache's
capacity. New n-grams still require reads. Compare the same
8K/33K prompts and C1/C4/C8 cohorts with the same layout, tracking
row hits, reads and engine prefill time independently.

The 1,048,576-slot cache reduced the median 33K cold engine
prefill from 21.92 s to 19.22 s. The three paired gains were
5.5%, 12.3% and 17.9%. The 8K median held at 6.11 s.
Across the six probes, rank-zero process reads fell from
79.54 to 73.71 GiB and rank one had the same reduction.
Over the full boot, including cohorts, rank-zero Engram
block reads fell from 5.83 million to 2.74 million and
row lookup hits rose from 47.1% to 75.2%.

The fixed 33,443-token cohorts took 23.11 → 20.53 s at C1,
20.51 → 18.68 s at C4 and 19.87 → 18.43 s at C8 in the engine.
Each width ran once per boot in the same order, and later
cohorts could reuse Engram rows. Outputs, prompts and zero
prefix hits matched across the paired cohorts and probes.
Both ranks agreed on the operation stream and stayed at
zero swap on executable `3a0e68216b6d`. This was one
boot per capacity. The successive prompts test a warm
Engram row cache with cold KV prefixes.

### Give reused Engram rows a second chance

The four-way Engram row cache evicts in insertion order
within each set. A sequence of new hash rows can therefore
evict a row that was reused since it arrived. The optional
`DGPP_ENGRAM_ROW_CACHE_CLOCK=1` marks hits with one reference
bit per way. On a miss, the hand clears and passes referenced
ways and replaces the first unreferenced way. A new row starts
unreferenced until it is reused. The reference bits fit in
the unused upper nibble of the existing hand byte, so the
1,048,576-slot memory allocation is the same. The native AIO
shadow planner and the row materializer use the same update.

The serving hypothesis is less exposed Engram read time
before the first consumer of a prefill chunk. In the earlier
capacity comparison the larger cache had a 75.2% row hit
fraction. One additional point of hits at that mix would
remove about 4% of row misses. If physical reads fell by the
same share and the exposed storage wait were still about
3.3 s as in the earlier 33K trace, the saving would be about
0.13 s. That is a sensitivity estimate. Current cache sizes,
packed scales, compute overlap and read-block reuse can
change the conversion from misses to elapsed time.

The host fixture constructs five actual colliding keys with
known payload and scales. It verifies that reuse saves one
miss under collision pressure, tests wrap after all ways
are touched, and checks exact output from the AIO planner.
The serving bracket holds AIO off to isolate replacement.
Compare 8K/33K cold-prefix probes and cold-prefix C1/C4/C8
cohorts with fixed prompt identity and report table-specific
reads, hits and misses. Native execution and serving results
are pending.

### Combined serving comparison

The combined candidate pairs compact routed grids and compact
SwiGLU with resident Engram scales, coalesced expert reads and
adaptive batch speculation. The reference uses the same binary
and indexed rotation. Both start with the cold prefill probes,
then run C1/C4/C8 decode, the tool fixture, the repeated
eight-request cohorts and the staggered arrivals.

The individual prefill legs saved about 3.56 s from scales
and 1.44 s from the compact kernels on a 33K prompt. The
combined run checks how much of those savings overlap. The
coalesced read leg also saved several milliseconds per code
pass, but adaptive speculation changes which experts miss and
can reduce the read windows that benefit from coalescing.

The same-binary private TP2 comparison (`3a0e68216b6d`) kept
all six one-token prefill outputs, 78 decode outputs, 72 mixed-cohort
outputs and eight staggered-arrival outputs identical; both
configurations passed all four tool turns and their follow-ups.
Both ranks had zero process swap, identical executable hashes
between legs and matching operation streams within each leg.

Median 33K cold engine prefill fell from 24.08 to 17.90 s,
with improvements of 23.2–25.8% across all three pairs.
The 8K median fell from 7.59 to 5.36 s, with more variation
in the control. Prefix hits were zero on these probes.

| Workload | C1 engine decode tok/s | C4 | C8 |
| --- | ---: | ---: | ---: |
| Prose, reference → combined | 26.36 → 28.70 | 55.64 → 74.02 | 67.19 → 88.26 |
| Code, reference → combined | 18.94 → 19.92 | 67.48 → 83.05 | 113.28 → 121.66 |

C8 prose verification passes took 225.69 → 159.88 ms and
accepted 1.16 → 0.99 predictions per request round. C8 code
took 236.02 → 214.14 ms and accepted 3.00 → 2.80. C1 code
acceptance and step counts were identical, with one repeat
2.45 ms/step slower and two repeats 9.42 and 14.36 ms/step
faster. These decode probes followed the long cold prefills on
each leg and therefore inherited that expert-cache history.

The fixed mixed cohort's C8 median service time fell from
10.29 to 8.49 s and read volume from 10.25 to 7.37 GiB per rank.
At C4, service time fell from 13.34 to 10.82 s; at C1, from
18.99 to 18.28 s. The single staggered cohort per setting
finished in 32.17 → 29.92 s. New-reader median TTFT fell
from 21.45 to 20.03 s, and the longest incumbent delivery gap
from 4.06 to 3.56 s. The four tool turns and follow-ups took
28.31 → 27.21 s at the service boundary.

### Lossless three-bit resident Engram scales

An exhaustive read of the six retained intervals per rank checked
3,072,084,752 scale bytes on rank zero and 3,072,098,048 on rank one.
Every E8M0 exponent was in 122–129. With eight scales per row,
three-bit storage reduces the resident copy from 2.861 to 1.073 GiB
per rank. The existing direct reader still issues the payload read,
expands the three bytes when it fills a row-cache slot and gives the
embedding the original eight E8M0 bytes. A resident row-cache hit
already has the expanded scales. Check that the unpack adds no
exposed gather time against the byte-wide scale copy.

The packed SSD layout's first serving attempt failed in deployment
validation, before either rank started. The directory now has path
validation and a launcher test for both ranks. The matched prefill
comparison covers the byte-wide and three-bit resident copies,
packed SSD rows and the split-plane reader. Verify each rank's open
packed files, row-cache counts, exact outputs and memory.

On executable `8776136aba26`, packed SSD rows and byte-wide resident
scales gave matching outputs, Engram cache hits and misses, zero
prefix hits and zero rank swap. Median 33K cold engine prefill was
19.49 s for packed disk and 19.40 s for resident bytes. The paired
33K results differed by at most 94 ms. Packed disk issued about
3% fewer Engram block reads over the six probes and three cohorts.
The startup estimate fell by 3 GiB. At the end of the matched
workload, available RAM was about 2.87–2.88 GiB higher per Spark.
The two packed tables occupy 48.83 GiB of local SSD per Spark.

The three-bit resident variant took 19.44 s at 33K and 5.51 s
at 8K, versus 19.40 s and 5.51 s with byte-wide resident scales.
Across the six probes and C1/C4/C8 prefill cohorts, outputs,
Engram block reads and row-cache counts matched. Both ranks
stayed at zero swap and agreed on operation streams. Post-run
available RAM increased by 1.77–1.79 GiB per Spark, in line
with the 1.788 GiB reduction in scale storage. The closing
byte-wide control took 19.46 s. Across all three paired 33K
probes, each packed format stayed within 0.5% of either
byte-wide control. Three-bit resident scales achieved that
with the original checkpoint files.

Reading both checkpoint planes from SSD took 22.88 s at 33K.
At the same row-cache hit and miss counts, rank-zero Engram reads
rose to 5.83 million versus 2.88–2.97 million with the packed disk
or resident-scale variants. Packed disk improved all three 33K
pairs by 14.3–17.2%. All six prefill outputs and the C1/C4/C8
cohort outputs matched. Both ranks stayed at zero swap and
agreed on their operation stream. These are one boot per
disk layout, with successive probes warming the Engram cache.

### Release the first Engram table as soon as its rows arrive

In the 33K prefill trace, six of the eight full 4,096-row chunks
spent 0.40–0.60 s waiting between the previous layer's stream
update and the first Engram gather kernel. Rank-local gaps summed
to 3.11 s and 3.28 s. Both ranks issued two consecutive reader
waves per prestage. In all six cases the first wave completed
its last read before the stream update finished, while the second
wave's last read aligned with the gather launch.

The current prestage event waits for both tables. The trial records
a separate event between the first and remaining gathers, so the
first Engram consumer can proceed once its own rows arrive. The
tables write disjoint regions. The final consumer and the next
prestage still join the whole gather before arena reuse. The
ordinary path and arithmetic stay unchanged.

The older trace bounds the possible saving at roughly 3 s for
that prompt. The larger row cache and resident scales should
shrink the exposed wait, and the second table's I/O can now
compete with expert reads and GPU work between layers 1 and 14.
Validate bitwise staged prefill and subsequent decode with the
existing CUDA fixture, then compare same-binary cold prefill and
C1/C4/C8 cohorts with three-bit scales, the larger cache and
`wo_a` row tiling active. A serving improvement requires time
saved at the first consumer to survive through the second.

The native CUDA fixture passed in both modes. The serving bracket
(`7ae0b568efd7`) kept 4,096-token chunks and matched all probe and
cohort outputs, Engram cache counters, and process read bytes on
both ranks. Cold probes had zero cached tokens. Rank operation
streams matched and both ranks stayed at zero swap.

| Engine prefill | Opening control | First table ready | Closing control |
| --- | ---: | ---: | ---: |
| 8K median | 5.016 s | 4.939 s | 5.009 s |
| 33K median | 16.714 s | 16.787 s | 16.783 s |
| C1, 33K total prompt tokens | 19.229 s | 19.202 s | 19.277 s |
| C4, 33K total prompt tokens | 17.618 s | 17.620 s | 17.664 s |
| C8, 33K total prompt tokens | 17.779 s | 17.778 s | 17.852 s |

The three 8K probes were 0.1–2.2% faster against each control, with
one candidate boot. At 33K, the differences changed sign between
controls. The earlier estimate of a seconds-scale saving did not
carry over to the larger cache and resident scales. The sampling
bracket recorded roughly 74.5–75.0 GB of NVMe reads per rank across
all three boots. The candidate stays opt-in. Separating a smaller
first-table wait from interference shifted downstream requires
timing both Engram consumers on this configuration.

### Confirm the prefill gains on the combined deployment

The larger Engram row cache and `wo_a` row tiling were measured
separately. The prior cache trial used file-backed scale reads, so
the 2.70 s gain at 33K includes scale I/O avoided on a cache hit.
Resident scales remove those reads before the row-cache change.
Compare the established compact prefill path with byte-wide
resident scales and both expert projection read modes, then enable
the larger row cache and `wo_a` tiling together. Their individual
gains give an optimistic 3.3 s saving at 33K. Payload read savings
and the first dependent projection determine how much carries over.
Use opening and closing controls and check the decode and tool
cohorts for changes from the different prefill cache history.

On `8776136aba26`, median 33K cold prefill was
17.82 / 16.80 / 17.78 s for control, combined candidate, and
closing control. The candidate was 4.7–5.7% faster in every
33K pair. Prompt and output parity held with zero prefix hits.
The 8K pairs ranged from 3.9% slower to 6.3% faster. All 78 decode
outputs, pass counts and accepted-token counts matched both
controls. Engine decode medians across C1/C4/C8 changed by at
most 1.1% against either control. The tool cohort passed in
25.49 / 25.09 / 25.54 s. In the fixed mixed cohorts, median service
time was 18.08 / 18.05 / 18.09 s at C1, 10.72 / 10.70 / 10.82 s
at C4, and 8.38 / 8.32 / 8.34 s at C8. The staggered C8 cohort
finished in 29.14 / 28.39 / 29.21 s. The outputs matched across
all those workloads, with zero rank swap and matching operation
streams within each leg.

Across the entire boot, the two rank-zero Engram tables issued
2.65 / 1.82 / 2.65 million reads. The row hit fraction was
51.2% / 66.5% / 51.2%. The rank-one counters show the same
change. These totals include the
prefill, decode, tool and arrivals workload. Engine prefill from
the six matched cold probes isolates the prompt-processing result.

The one-second NVMe samples cover the candidate and closing
control. For the third 33K request, estimated rank-zero reads
fell from about 603,000 to 146,000 and read volume fell from
16.97 to 15.05 GB. Mean read latency rose from 0.71 to 2.30 ms
as the mix shifted toward larger reads. Rank-zero I/O pressure
with all non-idle tasks stalled fell from 25.0% to 9.9%. The
first 33K pair saw a much smaller drop in reads, from about
633,000 to 603,000, and a similar engine-time gain. The counters
combine Engram and expert I/O, so they cannot separate the
contribution of the two changes. Both ranks tracked closely in
all six requests, with controller temperatures between 53 and
56 °C. The sampler started after the opening-control prefill.

### Reuse Engram workers across large gathers

The direct row reader creates up to 16 threads per large gather
and already has an optional persistent pool for small gathers with
multiple cache misses. Extend that pool to large gathers with
`DGPP_ENGRAM_PERSISTENT_PREFILL=1`. Each worker keeps its existing
row-cache sets, block buffers, sorted request order, and error
handling. The small-gather policy retains its own setting. The
first consumer can start as soon as the same set of reads and
copies completes, without a thread creation and join on every
gather.

A CPU-only replay on the development host served 49,152 cached
rows per gather with zero file reads. The opening control, pool,
and closing control medians were 1.143 / 1.073 / 1.236 ms.
Across 20 such gathers that difference would be about 1–3 ms.
The paired trace had a much larger profiler thread-initialization
outlier. A persistent pool also lets a follow-up trace separate
thread lifetime from time inside the read syscalls.

The eight host fixture tests passed with small-gather parallelism
disabled and enabled, including a comparison of output bytes,
hits, misses, read counts and bytes for both worker lifetimes.
The queued serving comparison brackets the pool with controls
at the same 4,096-token chunk size, three-bit resident scales and
1,048,576 row-cache slots per table. Each cold prefill request has
timestamped boundaries for the storage samples. The CUDA serving
comparison used executable `521a91c1e32d`. Both host fixtures
passed on Spark. All cold probe and cohort outputs matched
with zero prefix hits and rank swap. Operation streams matched
between ranks in every leg. The table gives engine prefill in
seconds for fresh workers, persistent workers, and fresh workers.

| Workload | Fresh | Persistent | Fresh repeat |
| --- | ---: | ---: | ---: |
| 8K cold, median | 5.241 | 5.321 | 5.088 |
| 33K cold, median | 16.795 | 16.872 | 16.852 |
| 33K total cold cohort, C1 | 19.300 | 19.314 | 19.306 |
| 33K total cold cohort, C4 | 17.714 | 17.692 | 17.691 |
| 33K total cold cohort, C8 | 17.777 | 17.803 | 17.830 |

The Engram read counts, bytes, hits and misses matched exactly
on each rank across the bracket. Total process reads in the
cold probe sequence differed by at most 0.02 GiB per rank.
The 33K treatment was 0.26–0.50% slower than the opening control
and ranged from 0.35% faster to 0.36% slower against the closing
control. The serving result leaves the projected 1–3 ms gain
unresolved. Keep persistent large-gather workers opt-in. The
block-touch trace is a separate test for avoidable reads.

### Measure reusable 4 KiB Engram blocks

Each direct-read worker currently holds one payload block and
one scale block. Two workers can fetch the same physical block
while filling rows in different cache sets. A worker can also
return to a block after its one entry was overwritten. The prior
read counts bound the volume of I/O, but do not say how often
either kind of reuse occurs on a real prompt.

The diagnostic records block touches after row-cache lookup,
including touches served by the current one-block buffer. It
records the worker, plane, physical offset, and whether that
touch issued a read. Each table retains its own trace. Offline
replay first checks the one-entry behavior for every touch,
then calculates the read counts for 2–64 entries per worker and
plane. A separate per-gather count of distinct fetched offsets
bounds the reads that sharing blocks between workers could save.
Both calculations hold the existing row-cache events fixed.

The host fixture produced identical block streams with persistent
and per-gather threads. It exercises a small dense file and serves
as a trace and replay check. The relevant estimate comes from the
queued 33K probe and C1/C4/C8 cohorts with the larger row cache
and packed resident scales enabled. Use those offset traces for
read counts. Their timing includes diagnostic overhead.

The capture on `70d5bc74e306` reconciled every recorded read
against the two Engram table counters on each rank, 880,870
reads on rank zero and 881,319 on rank one. Increasing the
per-worker payload buffer to 16 entries saved zero reads in
every replay. At 64 entries it saved five reads across the
four table traces. Perfect sharing within a gather could
avoid 0.25–0.27% of the reads in large gathers.

Among distinct blocks fetched in each large gather, just
0.39–0.40% were fetched by the immediately preceding gather,
1.95–1.97% in the previous eight and 5.75–5.83% anywhere
earlier in the capture. The last figure assumes retaining
the whole history of roughly 414,000 blocks per table. It is
an upper bound on reuse with the current row cache held fixed.

Combining all adjacent 4 KiB pages would reduce call count by
at most 3.58–3.60%. Reading aligned 64 KiB regions would cut
only 6.9% of the calls while transferring about 14.9 times
as many bytes. Preserve 4 KiB direct storage I/O on the 64 KiB
kernel. The trace gives little reason to prioritize another
block cache or coarser reads. Reducing submission overhead for
the existing sparse reads is a separate experiment.

### Batch Engram read submission with native AIO

Replay the captured 4 KiB payload offsets against the same
local SSD files. Use six actual 4,096-token gathers spanning
194–41,844 reads per table and rank. Keep each worker's
ordered offset sequence in both implementations. Compare
16 synchronous workers with a rolling asynchronous queue
at depths 16, 32 and 64. Rotate the depth order across three
opening and closing control pairs. Check every returned byte,
time the read phase, and report process CPU time separately.

The largest Engram gathers in the capture took 0.32–0.46 s
per table on each rank. A 10% storage-phase saving would be
worth at most 32–46 ms on those gathers before overlap with
computation and other reads. The replay excludes row-cache
planning, scale reconstruction, destination scatter, and
concurrent expert traffic. A processing gain here would
warrant a separate serving test through the first Engram
consumer.

The native replay passed byte parity on both Sparks. Depth
64 beat the faster control in all 72 paired samples across
the four rank/table combinations. The median wall and CPU
time were 36% and 33% of the faster controls. For the 24
largest-gather samples those fractions were 30% and 14%.
The roughly 42K-read gathers took 107–110 ms at depth 64
versus 363–381 ms for the opening controls. Read counts
and payload bytes were fixed. The isolated replay materializes
blocks in memory and excludes concurrent expert traffic.

`DGPP_ENGRAM_PREFILL_AIO=1` screens the large, miss-bearing
split-plane row gathers for a depth-64 queue. The planner
reproduces each worker's sorted request order with shadow
cache tags and submits at most 256 blocks per batch.
The ordinary row materializer consumes completions in order
and retains its replacement policy and short-block checks.
It copies row slices from the completed blocks directly.
At a batch boundary it retains only each worker's last block
per plane. On the captured resident-scale offset streams,
that reduces the estimated extra full-block copy volume
from 138–163 MiB to 9–10 MiB for the largest gathers.
The memory plan adds 5.25 MiB per table at the deployed
2^20 row capacity for shadow tags, victims and aligned data
scratch. Small and sampled warm gathers retain the existing
worker path. The host fixture matches exact bytes, row hits,
misses and file reads across repeated gathers. It also
checks that a failed batch can retire and retry.

The integrated test compares C1, C4 and C8 short prefill
and cold 8K/33K in serial 0/1/0 order. Verify the actual
asynchronous dispatch count, Engram read bytes and greedy
outputs, along with rank receipts. Budget the isolated 70%
large-read saving only against the storage wait that remains
exposed at the first downstream consumer. Serving results
are pending.

A native comparison kept both queues at depth 64 and replayed the
same captured offsets with byte-for-byte checks on both Sparks.
Waiting at each 256-block boundary and copying the completed blocks
into a full output buffer added a median 29.54 ms wall and 5.65 ms
CPU on 24 large gathers. The other 48 added 0.23 ms wall and 0.03 ms
CPU. This test charges both the queue boundary and the copy. The
integrated materializer consumes row slices in place, so its
consumer-side timing is still needed to measure the boundary cost.

An older 33,375-token two-rank trace identifies the wait at
the first Engram embed consumer. The opening chunk spent
89–95 ms waiting for its first table. Six subsequent
chunks on rank zero waited 510–655 ms each for the second
table's last read because the prestage event joined both
tables. Rank one had a similar pattern with one 3.43 s
SSD stall. Those rank-local waits overlap across the pair.
This trace predates the larger row cache and packed resident
scales. Use these consumer boundaries in a fresh timing
capture if the AIO serving bracket shifts completion time.

The bounded-reader replay compares the production 256-block
queue to continuous depth 64 using the same captured offsets.
It includes a full copy of each returned block to show the
cost of materializing every block. Serving copies only the
retained tail blocks, so the replay includes extra copy work.

The trace paired all 52 layer-1 and layer-14 gathers on each
rank in scheduler order, with zero overlap. In the 48 large
pairs, layer 14 started a median 44–47 µs after layer 1 finished.
The whole large-gather sequence spent about 4.4 s in each
table on each rank. The gap itself offers little to recover.
If batched submissions improve the read phase, a joint queue
can admit layer-14 work into slots that layer 1 can no longer
fill while preserving priority for the first consumer. Its
value depends on SSD contention and actual consumer readiness.

### Aggregate Engram statistics after each worker finishes

The 16 workers increment the same atomic hit, miss, read and
byte counters as they gather rows. On a warm gather the hit
counter still moves between cores for every row. Accumulate
counters locally inside each worker and publish them when it
finishes, including accrued counters when a read fails. This
leaves cache placement, file reads and output order unchanged.

All eight host fixtures passed for both implementations with
fresh and pooled workers. On the development host, a 49,152-row
read-free gather with pooled workers took 1.49–1.55 ms in three
controls and 1.28–1.29 ms in two treatments. At two gathers per
chunk that is about 0.4–0.5 ms of CPU work per chunk on that
host. Only the part ahead of the next dependent consumer can
reduce prefill time. The native Spark check also covers 24- and
192-row gathers to catch added overhead on the small path.

The native fixture reduced a read-free 49,152-row gather
from 2.05–2.12 ms to 0.80–0.87 ms with fresh workers and
from 2.07–2.12 ms to 1.18–1.19 ms with pooled workers.
At 192 rows the median fell from 4.00–4.10 to 3.06–3.14 µs.
At 24 rows the change was at most 0.04 µs. These are
per-table CPU timings. Two large gathers give about 1.8 ms
of possible CPU savings per chunk with pooled workers
before overlap. The native fixture used a synthetic input
with all rows resident.

On a separate development-host fixture, retain the request
vectors for normal-size gathers, and test carrying the
partition's set hash in each job. Four arms use the same
batched counters and distinct row bytes. Cold reads,
bytes, hits and misses match across arms, as do all output
bytes before and after warming. Retaining buffers alone
cuts the 192-row median from 5.15–5.17 to 4.54–4.55 µs and
the pooled 49,152-row median from 1.80 to 1.72 ms. Carrying
the hash adds little or regresses the large gather relative
to the buffer-only arm. Larger gathers keep temporary request vectors.

The native buffer-only test matched exact outputs and cold
counters on both Sparks at 192 and 49,152 rows. At 49,152
rows with pooled workers the treatment beat both nearby
controls on Spark-1. Spark-2 was mixed at 1.11 / 1.01 ms
against controls of 0.95 / 1.35 / 1.15 ms. The small
gather gained on Spark-2 but crossed the observed control
range on Spark-1 as the baseline warmed up. The native
results do not establish a repeatable serving gain.

### Bound listed decode attention address staging to live keys

In the TP2 checkpoint, each rank has 32 query heads. With 32 key
splits and the 512-key cap, each 16-head slab resolves at most 16
physical key addresses. The reference writes 512 addresses per
slab, filling the excess with -1, though the next shared-memory
gather only reads indices for live keys. The candidate confines
the address staging to those keys. The list and block-table guards,
zero-fill during the latent gather, split boundaries and merge
order stay the same. The existing empty-split optimization remains
available in both settings.

At 24 verification rows a full grid of 768 CTAs issues up to 3 MiB
of shared address stores in the reference and at most 96 KiB in
the candidate. These are SM-local stores. The expected benefit is
a shorter address stage before latent fetch, and the effect on the
attention output handoff needs a fixture and matched serving
measurement. Compare compressed-source kernel time and the finish
at C1, C4 and C8 with the same accepted work.

The FP4 fixture matched bitwise with bounded staging on and off,
with empty-split trimming enabled and disabled. On executable
`8776136aba26` all 78 short greedy outputs, decode steps and
acceptance counts matched both controls. Both ranks stayed at
zero swap and agreed on the operation streams. Median C8 code
decode was 134.30 / 133.56 / 133.20 tok/s in off/on/off order.
C8 prose was 96.56 / 96.69 / 96.92 tok/s. C4 code added
0.77–3.58 ms per pass against the opening control with identical
read bytes, and changed by −0.55 to +4.05 ms per pass against
the closing control. The C4 tool case completed correctly in
25.95 / 25.71 / 25.70 s. Serving impact is inconclusive across
these short prompts. Keep the switch opt-in and test shared
latent staging through the combine before choosing a default.

### Share the latent tile across head slabs in TP2 decode

At 32 local heads, both 16-head slabs in a listed attention block
belong to the same query row. They resolve the same keys, load
the same packed FP4 latent rows and independently expand them
into two shared-memory tiles. The candidate resolves and loads
one tile using all 256 threads. Each slab keeps its own queries,
score exchange, softmax and output accumulation.

The target geometry keeps 32 splits, group-eight merge and empty
split trimming. The trial requires bounded address staging and
whole query rows per CTA. Its dynamic shared-memory allocation
falls from 41,472 to 24,832 bytes per CTA. The number of latent
row load, unpack and staging instructions drops, while some of
the duplicate global loads may already hit in cache. The baseline
used 128 registers per thread. At 256 threads that alone limits
it to two CTAs per SM, so the shared-memory change cannot establish
an occupancy gain without compiled register counts.

The prior C8 trace spent about 35 ms per rank per pass in this
compressed-source kernel at 48 rows. A 5–10% improvement there
would save about 1.8–3.5 ms before overlap. Check compiled
resources and bitwise grouped output on the FP4 fixture, including
short lists and full 512-key lists. Time the serving path at 32K
and 64K with warm prefixes, following the kernel through attention
finish and checking read bytes and speculative acceptance.

The native mixed-list fixture preserved output bits. The
compiled variants used 128 registers per thread and zero local
memory. At 41 rows, kernel plus combine took 467.0 µs with two
latent tiles and 464.4 µs with the shared tile. At seven rows
the corresponding times were 61.9 and 64.8 µs. The observed
dynamic shared memory was 41,472 and 24,832 bytes. The reduced
allocation leaves the two-block register limit in place, and
the measured wide saving is smaller than predicted. Long-
context serving remains the check for scheduling and overlap.

The 32K and 64K warm-prefix bracket on `aca425b744a1` matched
all 104 outputs and exact prefix hits against both controls.
Both ranks stayed at zero swap and closed with matching
operation streams. Engine decode medians follow in off/on/off
order.

| Context and workload | C1 tok/s | C4 tok/s | C8 tok/s |
| --- | ---: | ---: | ---: |
| 32K prose | 33.71 / 33.79 / 33.34 | 71.35 / 71.05 / 71.04 | 87.93 / 87.84 / 86.69 |
| 32K code | 42.84 / 42.82 / 41.89 | 76.94 / 77.26 / 75.64 | 113.10 / 112.97 / 113.35 |
| 64K prose | 38.84 / 39.28 / 39.63 | 65.25 / 65.40 / 65.47 | 81.17 / 80.65 / 81.23 |
| 64K code | 61.05 / 62.05 / 61.94 | 85.66 / 84.99 / 86.28 | 113.31 / 113.30 / 114.42 |

Sixteen of 24 cells matched all engine and speculation counters
across all three legs. One cell changed per-position speculative
work. Both 64K C8 prose repeats matched engine work, speculative
work, and process read bytes. Their treatment passes took about
1.6 and 2.2 ms longer than the faster paired control. The one
positive wide fixture result was small and the C8 serving
medians did not reproduce it. Keep the shared tile opt-in. The
separate grid-order trial keeps this flag off.

### Schedule related attention splits together

At 32 local heads, one split CTA publishes 64 KiB of FP32 value
partials. With 48 query rows and full key lists, seven split strips
can leave 21 MiB live before the eighth split makes any group
mergeable under the original query-first CTA order. The L2 is
24 MiB and also holds queries, latents and other partials. This
is a footprint estimate. Actual CTA completion order and DRAM
writeback depend on scheduling and list lengths.

For at least 32 query rows, lay out the eight CTAs that share a
merge ticket consecutively in the grid. The split ranges, work
per CTA, empty-split handling, reduction order and output layout
stay fixed. The candidate uses the ordinary unbounded address
staging and leaves the existing shared-tile trial independent.
It trades some cross-query latent reuse for shorter partial
lifetimes, without imposing the residency constraint of a
thread-block cluster.

The saved 48-row trace put the compressed-source kernel at
about 35 ms per pass. A 5% reduction would save about 1.8 ms
before overlap. Check the actual grid and compiled resources in
41-row mixed-list and 48-row full-list fixtures, compare output
bits, and time through the first combine. Then bracket the
change on short and warm 32K/64K serving at C1, C4 and C8.
Smaller verification widths and the eight-split window keep
their existing grid.

The isolated FP4 fixture preserved the output bits. The
41-row mixed-list flash kernel took 429 / 327 / 430 µs
in opening / candidate / closing order. Its first combine
completed at 454 / 340 / 452 µs from flash launch. At 48
full-list rows those times were 753 / 434 / 738 µs for
flash and 793 / 460 / 783 µs through combine. The compiled
variants used 128 registers/thread and 41,472 bytes of
dynamic shared memory.

In a saved two-rank mixed-workload serving trace on
`d715d49b9c33`, the 32-row threshold reaches 3 of 11 C8
target passes at 32K and 2 of 10 at 64K. No captured
C1 or C4 target qualifies. On C8 it reaches 38 compressed
layers per qualifying pass. Across both ranks, the window
finished first at 370 of 380 eligible handoffs. Applying
the fixture's speedup range to the eligible compressed
kernels, with producer starts and window durations fixed,
would move the local attention join by an estimated mean
1.08–1.96 ms per C8 pass at 32K and 0.82–1.46 ms at 64K.
This estimate omits changes in contention, both ranks'
collective handoff and different routing populations.
The three serving legs used `88d0a4e136dc` from source base
`f5695755` plus the recorded patch. All 182 short and warm
outputs and prefix counts matched. Both ranks stayed at zero
swap and closed each leg with identical operation streams.

| C8 workload | Opening tok/s | Grouped tok/s | Closing tok/s |
| --- | ---: | ---: | ---: |
| Short code | 135.17 | 136.69 | 134.19 |
| 32K code | 117.67 | 119.59 | 116.82 |
| 64K code | 117.16 | 119.13 | 116.43 |
| Short prose | 98.74 | 98.50 | 97.47 |
| 32K prose | 82.42 | 81.45 | 81.22 |
| 64K prose | 78.28 | 78.43 | 77.88 |

Three warm C8 code repeats matched engine work against
both controls and saved 2.96–4.58 ms per pass. Read volumes
varied in those repeats. The other 64K code repeat used
different work against the closing control. All short C8 code
repeats matched decode work and improved against both, with
different prefill group shapes across the three arms. Short
C8 code completion fell from 8.19 and 8.13 s to 7.98 s.
Prose was mixed, and the tool fixture was 25.25 / 25.28 /
25.35 s. Keep the layout opt-in while testing its wider
dispatch range under matched read and workload conditions.

Every C8 pass in that capture has at least 24 verification
rows, while C4 peaks at 19. In a separate short-prompt
residency capture, lowering the threshold from 32 to 24
raises coverage at C8 from 0/106 to 80/106 prose passes
and from 40/60 to 54/60 code passes. Those C8 passes all
encountered an expert miss. C4 code also qualifies on
8/60 passes at 24, including four passes with 38–40 rows
when the serving configuration uses prompt-history lookup.
The threshold depends on packed verification rows.

Screen 24 and 16 as alternate
minimum row counts using the FP4 compressed and FP8 window
attention kernels on separate streams, joined by the
serving BF16 attention finish. Test mixed and full lists
from 7 to 48 rows on the same executable. Verify both
grids and match the final BF16 bytes. Choose a threshold
for serving only if the saving survives the join at the
additional widths. `DGPP_CSA2_GROUP_SPLIT_CTAS_MIN_ROWS`
overrides the default of 32 when the layout is enabled.

### Avoid materializing empty attention values

The existing trim path still writes a full zero-valued
partial for each empty compressed-attention group. With 32
local heads and a 512-element latent, each of those writes
is 64 KiB per query row. CSA2's finish uses the decoded
maximum to skip empty groups before it reads their value
partials. It needs the maximum and denominator sentinels
but can leave the value slots untouched.

`DGPP_CSA2_OMIT_EMPTY_ATTENTION_VALUES=1` enables this for
the CSA2 consumer. The generic listed-attention combine
still receives materialized zeros. The attention grid and
merge order stay fixed.

The mixed two-stream fixture avoids 1.31 MiB at 24 rows
and 1.81 MiB at 48 rows, about 5–7 µs if the same bytes
would have crossed DRAM at its advertised peak. L2 can
absorb some of the writes, and CTA completion can expose
extra time or hide it behind the window branch. Use full
lists as the no-empty-work control. Test with NaNs in the
unwritten values, verify that empty storage remains
untouched and compare the joined BF16 output against the
original path. Native timing is pending.

### Graph cache capacity for adaptive batch widths

The combined adaptive run recorded 259 target graph captures
including 243 replacements across 2,319 passes at the 16-variant cap.
The captures covered 71 distinct logged combinations of row count,
request count and output mode. The reference captured 16 with zero
replacements. For the adaptive run, the interval from recording the
collective variant to publishing the instantiated target graph had
a median of about 3 ms on each rank and summed to 0.82 s on rank zero.
That interval excludes the preceding graph recording and the waits
that put both ranks in capture state.

The separate short-prose Nsight trace paired 17 draft recaptures
per rank with the process logs. The rank-local median span from
`cudaStreamBeginCapture` through instantiation was 0.66–0.82 ms
at C4 and 0.69–0.81 ms at C8. Recording accounted for roughly
0.28–0.34 ms and instantiation 0.38–0.47 ms. These spans omit
the TP preparation and settlement before recording. They also
do not measure target graph capture.

The combined adaptive run had 53 scalar draft captures and 162
batched ones. Ignoring the request slot would reduce the 18
distinct logged scalar shapes to eight. The batched stream still
had 41 distinct logged shapes, with live request count and
accepted width both varying. Slot sharing can ease pressure on
the existing cap but cannot account for the bulk of the churn.
The log omits some parts of the runtime graph key and does not
record cache hits, so these counts cannot predict the exact
miss rate at a larger cap.

The opt-in cap of 32 increases the replay cache for target, draft and
append graphs. All three sets have distinct transport variant IDs.
Compared with the 16-variant configuration, repeat the same mixed
cohorts and staggered arrivals, checking captures, peak memory, GPU
memory headroom and complete request times. The CPU and GPU residency
costs grow as new variants are instantiated, so collect both ranks'
memory after the cohorts as well as at startup.

The opening 16-variant and 32-variant legs used executable
`8776136aba26`, completed with matching operation streams and
zero swap on both ranks, and matched all 72 mixed and eight
staggered greedy outputs. Target replacements fell from 139 to
65 across 1,351 and 1,350 passes. Draft replacements fell from
126 to 24. Despite the reduction, mixed completion medians
changed by less than 0.1 s at C1, C4 and C8, and staggered
completion changed from 31.24 to 31.06 s. The C4 tool workload
completed correctly in 24.80 and 25.08 s. Post-workload host
`MemAvailable` was 0.52–0.54 GiB lower with 32 entries. That
is a host-wide snapshot, so it includes allocations outside
graph residency.

The closing 16-variant control also matched all 80 responses,
with zero swap on both ranks and matching operation streams.
Its target and draft replacement counts were 139 and 105.
The 16 / 32 / 16 mixed completion medians were 17.07 / 17.00 /
17.07 s at C1, 10.26 / 10.32 / 10.32 s at C4, and
7.81 / 7.77 / 7.85 s at C8. Staggered completion was
31.24 / 31.06 / 31.04 s and C4 tool completion was
24.80 / 25.08 / 24.82 s. The C1 and C8 mixed cohorts showed
small gains, C4 mixed and staggered completion overlapped the
controls, and the tool cohort slowed. Keep 16 as the default
given those trade-offs and the roughly 0.5 GiB lower host memory
headroom per rank at 32.

The later exact-route capture reconstructed 477 target passes
and 47 distinct request-count and row-count shapes. At 16
entries, shape-only LRU reproduced all 107 capture decisions
in order, including the assigned variant IDs, on both ranks.
This verifies that the additional graph-key fields did not
change replacement in that particular capture.

| Target graph replacement replay | Captures across both repeats |
| --- | ---: |
| 16-entry LRU, measured and replayed | 107 |
| 16 entries, segmented LRU with 4/8/12/14 protected | 108 / 107 / 115 / 131 |
| 24-entry LRU | 102 |
| 32-entry LRU | 92 |
| 16 entries, offline next-use oracle | 82 |

Segmented LRU retains entries after a second hit and evicts
from the probationary segment first. None of the tested
splits reduced captures overall. Even the oracle could
avoid only 25 captures at the same capacity, or 0.052
per target pass. The oracle uses the future trace and
sets a bound for this fixed sequence. Keep the current
replacement strategy while testing where the speculative
policy itself changes which shapes are requested.

The 32K/64K two-rank trace joins every capture's CUDA lifecycle
calls to the corresponding rank-local server log. On each rank
it accounts for 49 target and 39 draft captures, including
33 target and 23 draft replacements. In the steady C8 window at
32K, five target replacements spend 38.2–41.2 ms in executable
destruction while the GPU is idle, plus 22.9–28.1 ms in target
instantiation. At 64K, seven target replacements spend
47.9–52.9 ms in executable destruction and 31.5–34.0 ms in
instantiation. These are separate rank-local sums over
2.60 s and 2.39 s windows, respectively. Draft executable
destruction costs at most 0.56 ms there. The trace observes
no target destruction in the corresponding steady C1/C4 windows.

At 64K C8, fully hiding target executable destruction would
recover at most about 2.0–2.2% of the observed rank-local
window from that API alone. The time can move to the first
new graph launch or to the peer if reclamation contends for
CUDA resources. To test this without increasing the permanent
cache cap, retain at most one already-quiescent target exec
until the replacement starts replay. Measure peak memory for
both execs and time through the following target fold before
judging the design. Variant reuse still requires the previous
replay and its transport activity to settle.

The staged experiment retains the settled executable through
replacement capture, then submits its destruction on a host
worker after the replacement graph and its completion event
are enqueued. The engine joins the worker after the replay
and transport finish. This bounds the overlap to one retired
executable per rank. The treatment counts retired graph
handles and measures the join, including any synchronous
fallback when the worker cannot bind the CUDA context.
Keep both the draft graph lifecycle and the target cache cap
fixed. The same-binary bracket checks short and warm C1/C4/C8
decode, tool completion, and rank parity. Measure the CPU
submission cost and GPU progress at the first consumer in
a separate capture if the throughput result diverges from
the predicted saving.

The opening control passed rank parity, zero swap and the tool
fixture. The treatment failed in its first C8 cohort, after both
ranks captured their first replacement at 30 rows. Approximately
60 seconds after capture, both Sparks reported NVIDIA Xid 43 and
rank zero returned CUDA error 719. Rank one subsequently logged
one submitted retirement, no normal join, and a transport watchdog
expiry at 120 seconds. The first timeout matches the duration of
the resident gate's device trap. The trace lacks the worker API
interval and the miss-service handoff, so it does not establish
which operation blocked progress. Keep asynchronous retirement
disabled. The teardown treatment has no valid throughput result.

The same 32K/64K trace also screens executable updates as a
way to avoid both destruction and instantiation. Using CUDA
graph-node creation order and names from GPU activity, match
49 captures and 152 replays per rank. The recovered shape keys
reproduce every LRU capture and variant ID. The current victim
matches the incoming graph's observed node sequence at seven
of 33 replacements. In the steady C8 windows it matches zero
of five replacements at 32K and two of seven at 64K.

Replaying the oldest victim with the same observed sequence
increases matches to 31 of 33 while keeping 49 total captures.
This replay uses the incoming captured sequence to pick the
victim. In serving, that decision precedes recording the
replacement's TP variant. It would need a shape-based predictor
that agrees across ranks. The recorded node sequence omits
dependency edges and leaves some node types unclassified.
CUDA can still reject a match. A synthetic two-stream fixture
with about 1,920 kernel nodes checks exact outputs after
successful updates and after topology rejection and replacement.
It times update against destroy plus instantiate on both Sparks.

A deterministic pre-capture rule groups target graphs by row
width and prefers the oldest graph in the new width's group.
It uses the same cache capacity on both ranks and needs no graph
metadata exchange. On the 152-pass trace it reduced total captures
from 49 to 47 and increased observed structural matches from
seven to 28. On an independent 44-pass miss-heavy trace, captures
rose from 26 to 27 and matches rose from one to eight. Two of ten
victims chosen by the width rule had different node sequences
there. Restricting the search to the eight oldest entries gave
46 captures and 12 matches in the longer trace and 26 captures
and two matches in the miss-heavy trace. The width groups were
chosen using the longer trace.

The staged synchronous treatment compares default replacement,
update of the ordinary LRU victim, and width-group victim selection
with update. It also requires matching snapshot and output modes
before attempting an update. CUDA remains the authority on
compatibility. Rejection falls back to fresh instantiation
and the ordinary synchronous teardown when async is disabled.
AArch64 syntax and deployment flag checks passed. Native CUDA
compatibility and serving impact remain open.

### Warm long-context speculation comparison

The same-binary short-context speculation-off control
(`3a0e68216b6d`) kept all 78 greedy outputs and passed the two
tool rounds. Both ranks stayed at zero swap and matched operation
streams. Median engine decode throughput with adaptive speculation
versus off was:

| Workload | C1 tok/s | C4 tok/s | C8 tok/s |
| --- | ---: | ---: | ---: |
| Prose | 41.30 → 34.19 | 82.52 → 80.91 | 94.19 → 101.61 |
| Code | 25.77 → 16.66 | 86.17 → 59.39 | 127.75 → 86.17 |

At C8, prose went from 72 passes at 149.81 ms each to 127 at
78.73 ms. Median storage reads fell from 4.73 to 2.50 GiB per
rank. In code, speculation reduced 127 passes to 39 and delivered
26.05 output tokens per pass, enough to pay for its 203.92 ms
pass versus 92.84 ms without drafts. The C8 mixed cohort was
faster with adaptive speculation (8.65 vs 9.39 s) even though
it read 0.78 GiB more per rank. Tool service time was 27.51 vs
29.86 s. The C8 prose result therefore motivates a selective
width change.

At C8, adaptive prose produced 1.76× as many tokens per pass
and took 1.90× as long per pass. It would need to save about
10.9 ms per pass to match decoding without drafts at that
acceptance. Adaptive code produced 3.26× as many tokens per pass
at 2.22× the pass time, leaving about 98 ms per pass before it
would lose its throughput advantage. At C4, adaptive prose had
about 1.9 ms per pass of headroom. These estimates use medians
from the matched short-context repeats. The break-even point
can move with context length and workload.

Measure C1, C4 and C8 at roughly 32K and 64K tokens using a shared
cached prefix and distinct prose or code suffixes. The candidate
retains coalesced expert reads and adds parallel projection reads
in the one- and two-miss decode cases. Under that read policy,
compare adaptive speculation, depth two and speculation off.
Keep lookup proposals off in all legs to isolate neural speculation.
Repeat the coalesced-only opening control at the end.

Record actual cached tokens and live rows, greedy output parity,
per-position draft attempts and acceptances, and storage reads by
rank. Longer histories change both attention cost and acceptance.
The comparison needs engine milliseconds per pass, generated tokens
per pass and full request time to identify which change dominates.

The 32K and 64K diagnostics completed with adaptive and disabled
speculation under the same parallel-read policy. Both used binary
`3a0e68216b6d`, built from `f5695755` with the recorded working-tree
changes. All 104 continuation outputs and cached-token counts matched.
Both ranks reported zero swap and matching operation streams.
Median engine decode throughput across two repeats was:

| Context and workload | C1 adaptive / off | C4 adaptive / off | C8 adaptive / off |
| --- | ---: | ---: | ---: |
| 32K prose | 33.64 / 29.32 | 71.03 / 68.94 | 88.08 / 86.02 |
| 32K code | 42.32 / 23.39 | 76.90 / 61.37 | 114.25 / 93.05 |
| 64K prose | 39.83 / 30.80 | 65.60 / 67.54 | 81.14 / 82.50 |
| 64K code | 61.66 / 31.75 | 85.42 / 69.51 | 113.85 / 93.46 |

At C8 prose, the adaptive pass delivered 15.20 tokens in 172.56 ms
at 32K and 14.07 tokens in 173.46 ms at 64K. The plain pass
delivered 7.92 tokens at both lengths and took 92.06 and 95.97 ms,
respectively. In both 64K repeats, adaptive would need to save about
2.9 ms/pass at its observed yield to tie plain. In 64K code, adaptive
still saved about 1.5 seconds of service time per C8 cohort. These short,
96-token continuations provide evidence for a workload-sensitive decision.

Across the 24 continuation phases, the target executed
966 adaptive passes versus 2,298 plain passes for the same 9,880
engine decode tokens. Each rank reported 126.42 versus 114.07 GiB
of target expert read payload, or 13.10 versus 11.82 MiB per
generated token. Whole-phase process reads were 143.98 versus
131.48 GiB per rank, including suffix prefill. The plain boot also
omitted the drafter's weights and scratch. Rank 0's startup plan
was 5.69 GiB smaller, so this measures the two serving modes in
full. The fixed-depth-two comparison is needed to guide a policy
that keeps the drafter loaded and changes depth per pass.

Fixed depth two kept the same 104 completions and cache hits on
that binary and read policy, with zero swap and matching rank
operation streams. Its engine decode medians in the same cells
were:

| Context and workload | C1 | C4 | C8 |
| --- | ---: | ---: | ---: |
| 32K prose | 35.99 | 70.29 | 88.06 |
| 32K code | 37.54 | 72.98 | 110.57 |
| 64K prose | 39.85 | 66.63 | 82.39 |
| 64K code | 49.84 | 84.68 | 111.90 |

At C8, fixed depth two lowered mean pass time in each matched
phase and emitted fewer tokens per pass. At 64K code it took 157.98 ms and emitted
17.67 tokens per pass, versus 193.53 ms and 22.03 tokens per
pass for adaptive. The two modes finished those cohorts in
7.96 and 7.93 seconds, respectively. At C8 64K prose, fixed two
and speculation off both took 10.38 seconds at the reported
precision. Across all 24 phases, fixed two took 1,118 target
passes with zero graph variants replaced. Adaptive replaced 220
variants across 966 passes. Both modes read about 126 GiB of
target expert payload per rank. A longer mixed cohort can show
whether those differences affect completion time under sustained load.

In the observed adaptive C8 rounds, the positions past two
accounted for at most 0.64 emitted tokens per pass on prose
and up to 5.58 on code. After bounding the effect of tokens
clipped at request completion, a depth-two cap would need to
save about 5–7 ms/pass on prose or 42–49 ms/pass on code to
break even at those observed yields. This is a budget derived
from the adaptive rounds. A depth cap changes the subsequent
rounds, draft scores, and expert routes.

The closing coalesced control matched all 104 greedy completions.
With parallel projection reads, the median paired decode-rate change
against the opening and closing controls was −0.17% and −0.35% at
C1, +0.47% and +0.70% at C4, and +0.24% and +0.45% at C8.
At C8 only four of the eight measured pairs beat both controls.
Target expert reads were 126.55 / 126.42 / 126.76 GiB per rank.
All three legs reused the same prefix token counts. The small
throughput differences leave parallel reads optional.

For the warm continuations, subtract the server's slot-to-first-token
duration from client-visible TTFT. The remainder includes preparation,
admission, transport, and any delay before the first visible token.
Across the first four legs the C1 median of this
remainder was 37–46 ms at 32K and 56–87 ms at 64K. At C8 some
requests spent more than one second outside the slot interval.
The per-request remainder cannot isolate tokenizer work. The server
already records preparation worker time, preparation queue time and
door-to-slot time. Collect the per-phase deltas from those counters
with the built-in tokenizer word cache set to 0, 10,000, and 0 entries.
This compares exact tokenization on repeated long conversation
prefixes while keeping GPU configuration and expert-cache policy fixed.

The opening cache-off run reconciles server door-to-first-token
time to door-to-slot plus slot-to-first-token, then subtracts
recorded worker queue and preparation time from door-to-slot.
On the 64K C8 repeats, mean preparation work was 39.7–40.2 ms
per request, and preparation queue wait was below 0.1 ms.
The rest of door-to-slot took 148.8–363.1 ms, followed by
305.2–925.4 ms from slot admission to first token. The worker
interval includes rendering, parsing and tokenization. The
unattributed door-to-slot time also includes the handoff from
the worker and engine admission.

The completed 0/10,000/0-entry bracket used executable
`3a0e68216b6d` from the tree based on `f5695755`. Both
ranks stayed at zero swap with matching operation streams.
All 52 responses and prompt/cache token counts matched.
Mean preparation time fell in every one of the 12 paired
cohorts against both controls. The median paired saving was
11.89 ms against the opening control and 11.25 ms against
the closing control. Preparation queue wait stayed below
0.2 ms. The slowest first token was earlier against both
controls in eight of 12 cohorts and later in two. Total
cohort wall time was lower against both controls in nine
of 12 cohorts and higher in two.

At C1, max client TTFT fell in all four cohorts against both
controls, by 4.8–22.4 ms against the opening control and
4.8–33.5 ms against the closing control. At 32K C4,
the second cohort's slowest first token went from
963 / 600 / 764 ms in run order. The first C4 cohort's
TTFT matched the closing control within 5 ms. The test used
repeated warm prefixes with a common text corpus. It supports
using the cache for preparation on that workload. The larger
occasional first-token gains depend on how requests reach
the engine and how the scheduler groups them.

The server log locates that admission delay at the cohort
level. Match each prefill start to its first token and retired
request by server request ID, then check prompt and cached-token
counts against the client phase. In the 64K C8 opening repeats,
three and two requests started prefill in the first group.
The remaining five and six started 582–584 ms and 208–210 ms
later, respectively. Even when every suffix was 2–18 tokens,
six requests waited roughly 210 ms for the next prefill start.
The trace shows the requests were split across scheduler
ticks. It does not timestamp preparation completion per
request, so it cannot show which later requests were ready
before the first walk began. Test that endpoint before choosing
an admission coalescing window. A window buys time only when
it creates a fuller first prefill group.

The deployment already sets a 3 ms idle admission gather.
The queued diagnostic compares 3/25/3 ms with tokenizer cache
capacity held fixed. It records preparation finish, HTTP
handoff, pending enqueue, scheduler submission and slot
acquisition on the rank-zero monotonic clock. The log includes
the submitted group size and whether the engine actually
applied the gather. No serving policy changes outside the
existing idle-only gather. For a lone C1 request the added
sleep is 22 ms. At C8 the later requests can gain back one
scheduler interval, up to approximately 210 ms in the shorter
opening burst, only if they reach the pending queue within
the expanded window and fit the same walk. Instrumented
cohorts diagnose that handoff before any uninstrumented
throughput claim.

The opening 3 ms arm joined all 52 warm requests to preparation,
pending admission, scheduler submission and prefill start. For
C4 at 32K, the three trailing requests became pending 8.8–9.9 ms
after the first. Their prefills started 150–432 ms later. At 64K,
the latest C4 requests became pending 17.3–17.9 ms after the first
and started prefill 343–391 ms later. In the two 32K C8 cohorts,
the entire burst reached pending within 7.5–9.3 ms. The trailing
requests still started prefill 735–1,173 ms after the first group.
None of these omitted requests had finished preparation before
the first group reached the scheduler.

Keeping those pending timestamps fixed, a 12 ms gather would
have included all requests in four of eight C4/C8 cohorts.
A 25 ms gather would have included all requests in seven.
The eighth was a 64K C8 cohort with two requests becoming pending
about 52 ms after the first. These counts give a scheduling
prediction. The first wave's actual duration, the changed expert
cache history and wall time still require the matched treatment.

The completed 3/25/3 ms bracket used binary `9581bf61e65f`
from `f5695755` plus the recorded build patch. Each arm matched
all 52 warm transcripts, prefix-hit lengths and computed-prompt
counts. The two ranks had matching operation streams and zero
swap. The 25 ms arm submitted all requests together in each of
the eight C4/C8 cohorts. The 3 ms controls did so in one of 16
cohorts between them.

| Warm workload | Engine prefill, opening/25 ms/closing | Cohort completion, opening/25 ms/closing |
| --- | ---: | ---: |
| 32K C4 | 1.074 / 0.917 / 0.943 s | 2.171 / 1.967 / 1.989 s |
| 64K C4 | 0.749 / 0.606 / 0.754 s | 1.722 / 1.568 / 1.757 s |
| 32K C8 | 1.295 / 1.072 / 1.374 s | 2.754 / 2.542 / 2.836 s |
| 64K C8 | 1.009 / 0.840 / 0.930 s | 2.478 / 2.284 / 2.426 s |

Each C8 pair saved 87–334 ms in engine prefill and 123–311 ms
in completion against the two controls. The last client's first
token came 153–380 ms earlier. Process read differences were
within 32 MiB per rank per cohort. Decode work changed in seven
of the eight C8 comparisons, so cohort completion is the
appropriate policy measure. Three C4 cohorts beat both controls.
The closing control already submitted all four requests together
in the fourth, where the longer wait added 31 ms to completion
and delayed the last client's first token by 57 ms. C1 first-token
time rose 12–43 ms. Earlier requests also waited longer at 32K
C8 versus the opening split groups, even as the cohort finished
sooner. These timings support a burst-sensitive window.

The prepared candidate keeps a discovery wait of up to 3 ms.
It can then wait up to the configured 25 ms deadline when requests
are still preparing. It releases when the pending batch fills the
engine's slots, or after discovery when preparation drains.
Both pending admission and preparation completion wake the engine.
The condition wait releases the queue lock, so the HTTP thread can
publish completed work while the engine waits. The rank-zero
scheduler still journals the resulting submissions in order.
The waiting policy only runs with an idle scheduler.

Compare fixed 3 ms, fixed 25 ms, preparation-aware 25 ms, and
a repeat of fixed 3 ms on the same binary. Verify the existing
preparation and disconnect tests on that binary with both modes.
On C1 with no other preparation in flight, expect the short wait.
At C4 and C8, record actual wait, first admitted group, first-token
distribution and cohort completion. A diagnostic replay must check
actual preparation timing for each arm because a different wait can
change the worker and cache histories. The candidate passed AArch64
syntax checking and is queued for native host tests and serving.

The next binary's opening 3 ms control and fixed 25 ms arm
both completed with matching outputs, cached-token counts, zero
swap and identical operation streams across ranks within each
arm. At C8, median longest client update gaps fell from
761 to 303 ms at 32K and from 782 to 444 ms at 64K.
The median C8 32K cohort completed 244 ms sooner, while the
C4 32K cohort took 143 ms longer. The wider fixed window still
missed at least one request in one of two C8 cohorts at each
context. All four C8 comparisons changed decode work, so these
timings measure the admission policy and its effect on batching.
These are comparisons with the opening control while
the preparation-aware and closing arms are pending.

For fixed cohorts that submitted the whole group, replay keeps
the observed pending times and clips the window to the later of
the last pending publication and the 3 ms discovery deadline.
Assuming no unrelated preparation, that would preserve the
group while saving a median 22–24 ms at C1, 12 ms at C4 and
10 ms at C8 in the new fixed arm. This estimates the removable
wait. Earlier submissions can change preparation and scheduling
in serving. The longest client update gap also includes time
spent prefilling peers and response delivery.

The preparation-aware arm completed the same 52 outputs and
prefix hits. C1 used a 3.15–3.29 ms measured gather. It submitted
all four C8 cohorts as full groups, with gather durations
of 11.7–23.2 ms. Against fixed 25 ms, the median C8 cohort
time moved from 2.525 to 2.496 s at 32K and 2.393 to 2.281 s
at 64K. Median last-client first-token latency moved from
1.323 to 1.223 s and 1.189 to 0.986 s. The fixed window
finished the last 64K C8 repeat 5 ms earlier.

The closing 3 ms control passed exact outputs and prefix
counts, the shared binary check, both rank operation streams,
and zero swap. Ready-aware admission finished every C8 cohort
46–271 ms sooner than the faster of the two 3 ms controls.
It reduced the longest client update pause by 301–402 ms and
reduced engine prefill by 32–270 ms against the faster control
for each respective metric. Prefill starts in the treatment
clustered within a few milliseconds, while split admission
sometimes left the later prefills hundreds of milliseconds
behind. Decode work differs in several matched-output cells,
so the engine decode rates describe the resulting batch shapes.
C1 completion varied around the controls. The two 32K C4
cohorts took 22–25 ms longer than the faster 3 ms control.
At 64K C4 they were within 3 ms.

These cohorts capped output at 16 tokens. A separate warm
32K bracket holds the binary and four policies fixed and tests
two diverse panels at C1/C4/C8 with 128, 384 and 768 output-token
caps. It records exact-prefix lengths, admitted group sizes,
actual completion lengths, per-position speculation, engine
prefill and decode, client gaps, and cohort completion.

Repeated long prompt segments also offer an upstream way to
reduce preparation. The tokenizer already splits the rendered
prompt at added tokens. A small per-tokenizer cache stores the
exact ordinary bytes and their token IDs only for complete
segments of 8–512 KiB. It reuses the same normalization and BPE
path on misses. It never splices token IDs into an ordinary
segment whose bytes changed. The added-token scan still runs.
Eight resident entries bound key and token payload to 36 MiB
per tokenizer. Cache hits copy an immutable entry reference
under a short lock and compare bytes and append IDs after
releasing it.

The staged option keeps the word cache enabled in both
benchmark arms. Host tests passed exact IDs for distinct
suffixes, a one-byte change in the shared segment, and
concurrent hits. The native probe uses the actual checkpoint
tokenizer and times repeated 192 and 384 KiB segments at
C1/C4/C8. Full HTTP preparation and scheduling savings
remain unmeasured.

The rank-zero idle loop polls for engine work every 5 ms. On
the two observed arms, the C1 time from first pending publication
to first scheduler submission, minus the configured sleep, was
0.26–4.80 ms. That includes the poll delay, timer overshoot and
lock acquisition. A notification can remove the wait for the
next idle poll while keeping the same periodic disk and peer
checks. An earlier start can also close a gather sooner. At the
earliest possible start, a fixed 25 ms deadline would have missed
the last one or two requests on both 64K C8 cohorts in its own
arm. They reached pending 25.7–27.7 ms after the first request.

The queued notification trial holds the preparation-aware 30 ms
maximum fixed in both controls and treatment. Check C1 wakeup
against identical first-group sizes, and require no loss of first
group membership at C4/C8 before treating a shorter idle
handoff as a serving win. This patch shares the admission
condition variable with the earlier candidate and keeps
the 5 ms timeout. Native and serving measurements are pending.

The closed preparation-aware 25 ms arm records a median C1
publication-to-gather delay of 3.34 ms, a 3.16 ms gather and
0.028 ms from gather end to scheduler submission. The first
interval includes the idle tick and any other work ahead of
gathering. Earlier wakeup primarily targets that interval.

Replay the pending publications from five completed warm
diagnostic arms, with 20 cohorts per concurrency. Starting
the cap at first publication gives these full-group counts.
This is fixed-timestamp coverage before any early release
or change in preparation work.

| Full initial groups | 20 ms | 25 ms | 30 ms | 35 ms |
| --- | ---: | ---: | ---: | ---: |
| C1 | 20/20 | 20/20 | 20/20 | 20/20 |
| C4 | 17/20 | 18/20 | 18/20 | 18/20 |
| C8 | 9/20 | 14/20 | 18/20 | 19/20 |

At 64K C8, a 25 ms cap would leave eight requests out of
their initial groups across ten cohorts. A 30 ms cap leaves
one out. One separate 32K C8 arrival took 54.8 ms to reach
pending and falls outside every tested cap. The samples reuse
the same prompt family across arms. Their counts describe
coverage of these traces. Check actual cohort membership in
the 30 ms notification bracket before changing the default.

The opening 30 ms control with notifications disabled formed
full initial groups in all eight C4/C8 cohorts. Its median
C1 publication-to-gather delay was 0.58 ms, with a 3.30 ms
gather and 3.92 ms from publication to submission. This shows
how the idle-poll phase can change across matched workloads.
Use the closing control and per-cohort clocks when evaluating
sub-millisecond wakeup gains.

The notification treatment passed matching output, prefix,
binary, swap and operation-stream checks against that opening
control. Median C1 publication-to-gather moved from 0.58 to
0.11 ms and publication-to-submit from 3.92 to 3.30 ms.
All four C8 initial groups remained full. One 32K C4 cohort
went from four initial requests to three. Its fourth request
published 50.3 ms after the first, outside even the 30 ms cap,
whereas all four opening-control publications were within
0.015 ms. The fourth request began prefill 949 ms after the
first in the treatment. The gather logged no extension in
either case. This is a publication outlier in the treatment,
so the opening pair cannot attribute the split to the earlier
wakeup.

The closed bracket matched all 52 outputs and prefix counts
per arm, verified both executable hashes and zero swap, and
matched the rank operation streams. Opening, notification
and closing C1 median publication-to-gather times were
0.578, 0.107 and 2.018 ms. Publication-to-submit times were
3.922, 3.304 and 5.278 ms. The notification shortened the
local wake interval. End-to-end C1 times varied. C8 formed
full initial groups in four, four and three of four cohorts.
Two requests in the closing 64K split published about 79.5 ms
after the first, outside the 30 ms cap. C8 median cohort wall
times were 2.526, 2.489 and 2.508 s at 32K and 2.262, 2.262
and 2.431 s at 64K. The 64K closing median includes the split.
The comparison establishes a wakeup saving. End-to-end
results do not establish a consistent improvement.

An additional host fixture uses the service's real admission
wait with a long timeout. It checks requests published before
and during the wait, then drains them through the engine. It
also checks shutdown while the queue is empty. The fixture
cross-linked for AArch64 and awaits native execution.

The opening diagnostic put the reference and task together in one
user message. At 64K, prose reused 65,664 tokens, but the first
code request reused zero. Its nearest saved snapshot shared 65,760
of the 65,799 prompt tokens. The 65,664-token seed snapshot was
outside that request's eligible cuts. Bounded DeepSeek prefill
keeps snapshots at saved positions and omits the extra body cut.
The request consequently spent 37.87 s in cold prefill. The retry
puts the reference in a complete chat turn and adds each task after
that turn. The native renderer check confirmed the same assistant
boundary in the prime and continuation. Serving must still confirm
the cache hit for every request.

The retry's opening adaptive control reused the prefix in all
104 continuations. The 32K requests reused 32,768–32,896 tokens
and the 64K requests reused 65,664–65,792. Both ranks stayed
at zero swap and matched their operation streams. In the second
C8 prose repeat, 32K and 64K target cycles took 172.34 and
171.60 ms per pass, while emitted tokens per pass fell from 15.20
to 14.07. Engine decode fell from 88.20 to 82.02 tok/s. The
64K phase read 13.51 GiB per rank versus 9.84 GiB in the 32K
phase. These cells show fewer tokens per pass driving the
observed rate difference. The prompts and resident expert sets
also differ at the two context lengths.

The separate two-rank GPU capture uses a common long prefix
per context and the same mixed short suffixes at C1, C4 and C8.
It samples complete verification graphs after all requests have
received a first token. Report the actual target row count and
time when each of index selection, attention, experts, dense
projections and waits is the only traced category active.
Report overlapping time and CUDA copies separately. Compare
only widths present in both contexts before attributing the
cost to context length. Use the uninstrumented runs to choose
the serving policy.

Even with a matching prefix, expert residency can dominate an
individual cell. At 32K, C1 code kept 3.39 committed tokens per
pass while the two repeats moved from 147.86 to 63.79 ms/pass.
Process reads across each complete phase fell from 15.30 to
1.04 GiB per rank. Compare each repetition with its counterpart
and keep both read volumes visible when attributing a gain to
speculation or reader scheduling.

### Let batch confidence stop after one prediction

Across the adaptive C8 short-prompt repeats, the second draft
position contributed 468 accepted tokens in 1,551 prose request rounds
and 609 in 813 code rounds. That is 0.302 versus 0.749 accepted
tokens per round from position two. The production-shaped confidence
comparison begins pruning at position three. Letting it prune at
position two may cut verification rows for low-confidence prose
while retaining them for higher-confidence code.

`DGPP_DSV41_BATCH_DRAFT_MIN_DEPTH=1` applies the existing
prefix-survival test to the second prediction. For requests that reach
second-position scoring, its confidence logit arrives with that work.
Pruning then saves target verification and any subsequent redrafting. The scalar
path and the current grammar rule still apply. If the first position's
already available survival is at or below the cutoff, the second
position cannot cross it. The trial exits that request's draft chain
before scoring the second position and skips the call if all requests
have stopped. This uses the existing mapped logits and needs no extra
device synchronization. Compare against
minimum two on the same binary at C1, C4 and C8, with both projection
read modes and an opening and closing control.

The eager DSpark acceptance counters count attempts through the
first rejection. They undercount the rows fed to the target.
In the older two-rank prose trace, C1 fed 39 proposal rows and
judged 24, C4 fed 186 and judged 94, and C8 fed 373 and judged
190. Each cell ran 13 physical passes and both ranks agreed
on all recorded target shapes. The acceptance counters still
matched the 11, 58 and 118 accepted proposals. Keep accepted
tokens per round for quality of the draft. Use the target feed's
own shape and the measured time around the verify call to
attribute any performance change. The follow-up runs with the
existing per-pass timing enabled, holding lookup and projection
read settings constant. It reconciles each rank's logs against
the scheduler's pass and emission counts.

The same capture locates one C1 stall at target completion polling.
The target graphs took 60.07 and 60.00 ms. Rank zero's engine thread
made no recorded CUDA API call for 21.70 ms between its last not-ready
event poll and its successful poll, which started 7.20 ms after the
last target kernel and returned in 21 µs. Rank one polled successfully
within 6 µs of its own target ending, then logged 7.49 ms in token pick
while waiting for rank zero. The median completion-to-poll interval
was 5.6 µs on each rank across 39 replays per rank. This was the only
interval over 100 µs. The trace localizes the stall to the engine
thread before the final poll. CPU context switches and host-only work
were outside the capture, so it cannot identify the reason for the
polling interruption.

The uninstrumented comparison on `8776136aba26` preserved all 78
greedy completions against both controls. Both ranks had zero swap
and identical operation streams within each leg. Median engine decode
in the minimum-two, minimum-one, minimum-two sequence was
83.53 / 89.15 / 83.43 tok/s for C4 prose and
96.94 / 100.27 / 96.14 tok/s for C8 prose. The prose gain held
in every repeat against both controls. Against the opening control,
the read-free C4 repeat shortened passes from 89.43 to 81.40 ms
while increasing their count from 68 to 70. At C8 the same work took
78 instead of 72 passes and phase reads fell by 0.67–1.64 GiB per rank.

Code medians were 92.53 / 91.59 / 92.92 tok/s at C4 and
134.19 / 133.24 / 133.71 tok/s at C8. The C1 code improvement
coincided with lower read volume after the preceding prose cells.
C1 retains its scalar draft rule. The tool case completed correctly
in 25.70 / 25.53 / 25.73 seconds. The short workloads support minimum
one for prose and slightly favor minimum two for code.

The instrumented opening control on `8776136aba26` matched
the target feed, accepted counts and stage timing records to
all 12 scheduler phases across both ranks. Its first and
second repeats used the same pass counts and nearly identical
total feed rows per cell. In the second repeat, engine time
per pass fell by 11–27 ms across C1, C4 and C8. Target
verification accounted for almost all of the reduction. For
C1 prose, verification moved from 66.52 to 44.81 ms/pass and
draft from 5.05 to 4.98 ms/pass. The two phases had identical
acceptance and fed four rows on every pass. Corresponding
process reads fell from 3.47 GiB per rank to zero at the
measurement resolution. These read counters include prompt
processing and cannot assign individual waits to SSD I/O.

At C8, the opening control sent 1.52 target rows per emitted
token for prose and 1.32 for code. Of the offered proposals,
18.9% and 14.2% respectively followed an earlier rejection
and were never judged. The stage comparison will attribute
changes to the number of passes and to draft, verification,
pick and commit cost per pass. Compare each repeat with its
matching controls because storage warming changes verification
cost substantially with the same logical workload.

The timed floor bracket inherited prompt-history lookup from
its serving template. Both ranks of the treatment resolved
`lookup_draft=true` and `lookup_tail=58`, alongside a neural
depth of five, and enabled the history and grammar proposal
switches. The recorded requests had no active grammar. In
the opening control, four C4 code passes fed 38–40 rows with
four live requests, compared with a maximum of 24 from five
neural proposals each. Across the two repeats, those passes
contained at least 60 additional rows and the workload accepted
two proposals past position five. C8 code also accepted two
past position five despite staying within the aggregate feed cap.
Counts below the cap can still contain history proposals.
Use these results for the inherited serving configuration.
A separate queued bracket explicitly disables all proposal
injection, checks the resolved config on both ranks before
traffic and rejects any observed feed or judged position
beyond the five-proposal neural limit.

The instrumented bracket closed with all 52 outputs per leg
matching, zero swap, and matching rank operation streams. At
C8, the one-proposal minimum sent 140–154 fewer feed rows in
prose, with four or five additional passes. The shorter average
verification saved 646–792 ms at the treatment's pass count,
while the additional passes cost 580–735 ms at the controls'
pass times. Total engine decode was 30–127 ms faster. C8 code
sent 15 fewer rows with two additional passes and was 19–87 ms
slower. At C4 the treatment saved 81–148 ms in prose and
57–153 ms in code. The C4 code cohorts also read 274–960 MiB
less per rank. These stage timings include instrumentation.
The four C4 code passes above the neural feed limit accounted
for about 11% of verification time in the opening control.

For sequential homogeneous cohorts, weight engine milliseconds per
emitted token by each class's share of generated tokens. From the
paired medians, the minimum-one policy breaks even at 85–88% code
tokens at C4 and 87–91% at C8 against the two controls. Including
prefill and queueing, the corresponding service-wall estimates are
88–92% and about 88%. These estimates apply to the short cohorts
in this bracket. A batch containing both classes can have different
verification widths, expert reuse and SSD reads. The C1 difference
does not estimate any floor effect because the scalar policy stays
the same.

The mixed-workload bracket on `d715d49b9c33` kept all 96
greedy outputs and their prompt/cache counts identical.
The tool workload passed in each leg. Both ranks reported
zero swap and matching operation streams. Rates below are
engine decode medians with minimum two, one, and two.

| Mixed workload | Minimum two | Minimum one | Minimum two repeat |
| --- | ---: | ---: | ---: |
| Short C1, tok/s | 49.34 | 49.39 | 49.35 |
| Short C4, tok/s | 81.36 | 82.34 | 81.32 |
| Short C8, tok/s | 105.03 | 106.24 | 104.93 |
| Warm 32K C4, tok/s | 70.37 | 71.43 | 69.99 |
| Warm 32K C8, tok/s | 90.56 | 93.21 | 91.18 |

Minimum one improved every paired C4 and C8 engine decode
sample. At warm 32K C8 it saved 12.2–16.3 ms per pass despite
taking more passes. The emitted median fell from 15.05 and
15.20 tokens/pass in the controls to 14.21. The second
position contributed 0.38 accepted tokens per draft round
instead of about 0.45. The shorter passes saved 139–248 ms
of engine time per warm C8 cohort against the paired controls.
Median warm C8 service time was 9.740 / 9.616 / 9.679 s.
Median warm C4 service time was 6.338 / 6.456 / 6.668 s,
with suffix prefill and queueing included.

Across the whole boot, minimum one increased target passes
from 1,492 and 1,491 to 1,524 and graph replacements from
173 and 169 to 264. Target expert reads fell to 7,224 from
7,728 and 7,714 per rank. Both ranks reported those same
counts. The mixed result supports minimum one as a workload
option. The homogeneous code result remains a trade-off,
and the long-context test here covers 32K only.

An instrumented repeat on `8776136aba26` disabled history lookup
and grammar injection. Both ranks logged no feeds or judged
attempts above the configured five-proposal neural limit. All
52 short-cohort outputs matched across each comparison, with
zero prefix hits, zero rank swap and identical within-arm
operation streams.

| Short workload | Minimum two | Minimum one | Minimum two repeat |
| --- | ---: | ---: | ---: |
| C1 prose, tok/s | 35.26 | 35.28 | 35.29 |
| C1 code, tok/s | 42.64 | 43.39 | 42.45 |
| C4 prose, tok/s | 80.70 | 82.90 | 80.83 |
| C4 code, tok/s | 88.47 | 91.26 | 88.65 |
| C8 prose, tok/s | 101.51 | 102.68 | 101.29 |
| C8 code, tok/s | 132.81 | 131.33 | 130.92 |

In the read-free C4 prose repeat, minimum one fed 499 instead
of 574 target rows over 52 instead of 48 passes. The shorter
verification passes saved 479–486 ms at the treatment's pass
count, and the four extra passes cost 361 ms at the controls'
pass times. Net engine decode saved 130–134 ms. C4 code sent
ten fewer rows with identical acceptance and pass count, but
process reads also fell by 295–825 MiB per rank. At C8, the prose
gain held even with five extra passes. Code sent 15 fewer
target rows but spread the work over 32 rather than 30 passes.
The extra passes cost 370–402 ms, close to the total saving
from shorter passes. C1 retains its scalar policy and the
C1 code rates include changed reads from earlier cohorts.

### Keep the steady batch at one or two proposals per request

A fixed batch cap of one normally fits C8 verification in
16 target rows. Two proposals can use 24 rows, where the
shared expert and some routed experts use the longer kernel.
The cap applies to batched redrafting. A request arriving
with drafts already produced by the scalar path can carry
more rows through the transition. Measure those tails separately
when profiling the feed.

Using the three short adaptive repeats, the first-position
acceptance was about 0.59 per draft round for C8 prose and
0.87 for C8 code. Holding observed live requests per pass and
first-position acceptance fixed gives depth-one break-even
times of 118 ms/pass for C8 prose and 97 ms/pass for C8 code.
The corresponding estimates at C4 are 69 and 79 ms/pass.
These are thresholds for the full decode pass, including the
draft. New round boundaries can change acceptance and routes.

Compare adaptive minimum two, fixed one, fixed two and a repeat
of the adaptive control on the same binary and projection read
settings. Disable batch confidence in the fixed arms and keep
lookup and grammar proposal injection off throughout. Keep the
scalar proposal rules. Measure separate prose and code at C1,
C4 and C8, short mixed batches, warm 32K mixed at C4 and C8,
and tool requests. Use the paired controls to distinguish a
shorter pass from a change in the number of passes or expert
reads.

The completed adaptive opening control provides a
break-even budget for the neural-only comparison. Remove
the observed accepted positions after the proposed cap
and bound how many were already clipped by request limits.
At the measured throughput, the resulting time per lost
token gives the engine time that must be saved per pass.
The table gives the medians of the lower and upper budgets
across repeats. A new cap can change later proposals, expert
reads, request tails and the number of passes.

| Workload | Concurrency | Save for cap one, ms/pass | Save for cap two, ms/pass |
| --- | ---: | ---: | ---: |
| Short prose | C4 | 20.32–20.67 | 4.06–4.42 |
| Short prose | C8 | 27.60–29.62 | 5.18–7.19 |
| Short code | C4 | 60.25–62.99 | 29.85–32.59 |
| Short code | C8 | 97.86–100.55 | 58.91–61.59 |
| Warm 32K mixed | C4 | 34.53–36.22 | 14.88–16.56 |
| Warm 32K mixed | C8 | 52.41–54.16 | 22.06–23.80 |

The private TP2 comparison used binary `d715d49b9c33` from
`f5695755` plus the recorded build patch. All four arms passed the
C4 tool turn, matched the 78 short completions and all mixed-cohort
outputs and cache-hit counts, and had zero process swap on both ranks.
Operation streams agreed between ranks in every arm.

| Median short engine decode, tok/s | Opening adaptive | Fixed one | Fixed two | Closing adaptive |
| --- | ---: | ---: | ---: | ---: |
| C1 prose | 39.37 | 39.18 | 41.64 | 39.90 |
| C1 code | 27.52 | 30.15 | 27.81 | 27.24 |
| C4 prose | 83.24 | 83.44 | 83.15 | 82.99 |
| C4 code | 91.29 | 72.98 | 85.64 | 92.06 |
| C8 prose | 96.61 | 104.87 | 97.60 | 96.84 |
| C8 code | 133.63 | 112.31 | 123.99 | 133.40 |

At C8, fixed one cut the short prose median pass from 146 to 111 ms
and took 87 passes versus 72. The same cap cut code from 195 to
126 ms per pass, but it needed 72 passes versus 39. Code read volume
rose from 12.52 to 12.81 GiB per rank, while prose fell from 4.73 to
3.61 GiB. C1 ran the same pass counts and accepted the same tokens.
The differences in its rates include cache carryover between phases.

On both warm 32K C8 mixed repeats, fixed one gained 5.2–6.3% in
engine decode against both controls and saved 0.17–0.50 s in
cohort completion. It added 10–11 passes and saved 35–39 ms per pass.
Process reads fell 0.39–1.56 GiB per rank. Fixed two also improved
engine decode on both C8 repeats, by 0.4–1.4% against both controls.
At warm C4, fixed one was virtually flat and fixed two improved decode
by 1.46–2.28 tok/s with mixed cohort completion. The C4 tool sequence
took 25.91 / 26.95 / 26.74 / 25.57 s.

Keep adaptive depth as the general policy. A one-proposal cap is a
candidate for C8 when confidence and actual target-row count predict
that shorter passes will pay for the lost accepted tokens. The code
results rule out selecting it by concurrency alone. This comparison
disabled history lookup and grammar proposal injection.

### Bound draft work at request retirement

The eager engine verifies and redrafts before the scheduler applies
the remaining output budget. For length-terminated requests in the
128-token short adaptive control, the scheduler dropped 6/9, 6/30,
and 42/42 accepted tokens across the three prose/code repeats at
C1, C4 and C8. These counts come from live decode slots plus accepted
draft tokens minus the decode tokens that the scheduler published.
They do not count unjudged target rows.

In a separate instrumented 96-token comparison, the full draft clock
of the cohort's final pass was 4.58–8.40 ms on rank zero across 36
cohorts, or 0.06–0.28% of engine decode time. Both ranks agreed on
the pass containing each request retirement. The final clock includes
work beyond the redraft, so this is an upper bound on skipping the
redraft when all remaining requests retire together. The cost of
removing individual retiring slots from a still-live batch is
unmeasured. A budget-aware implementation would also need to preserve
the draft-ring position for any armed rolling snapshot or eligible
retire-time snapshot. Keep this behind changes that save work every
pass, and test output limits near prefix alignment if reopening it.

### Calibrate the batched confidence cutoff

The eager batched path uses the same 0.30 prefix-survival cutoff
at every live width. It approximates a 3 ms marginal verification
row at 0.1 output tokens per millisecond. The marginal cost can
change when a proposal crosses a kernel tile boundary or requires
another expert read. The minimum-one and fixed-depth tests can
show the cost of a different offer policy. They do not establish
whether the confidence logits identify which proposals to remove.

The staged diagnostic pairs each offered batched logit with the
next target verdict for that slot and position. It separates the
observed prefix-survival rate over offered positions from
conditional accuracy among positions that the target judged.
It also reports how many verification rows a stricter cutoff
would remove and how many accepted proposals those rows supplied
in the observed rounds. Measure C1, C4 and C8 prose and code, and
report the coverage of batched logits because scalar redrafts and
unverified offers are outside this sample. The replay cannot
recover outcomes for proposals the original policy pruned or
predict how later rounds and reads would change. Use a matched
uninstrumented serving comparison for any cutoff selected from it.

The two-rank capture on `02d0723c75c5` reconciled all 12
short-prompt phases with the target feed and accepted counts.
The scalar C1 path supplied no batched logits. At C8, second
position conditional confidence averaged 0.516 for prose and
0.790 for code, against measured acceptance of 0.610 and 0.826
among drafts that reached judgment. The head underestimated
the second position on both workloads.

Keeping the 0.30 cutoff and allowing it to prune the second
position removed 410 of 1,588 proposal rows in the two C8 prose
repeats and 36 of 1,524 in code. The frozen-round replay gave
up 74 and 8 raw accepted tokens, respectively. To break even
at the measured raw committed-token rate, it would have to
save an average 1.78 ms per removed prose row and 1.65 ms per
removed code row. Raising the cutoff to 0.35 with minimum one
increased those break-even costs to 2.15 and 2.00 ms.

Under the same 24-row budget, prioritizing prefix-survival
confidence kept more accepted proposals than taking proposals
in position order. Per C8 prose repeat, both removed 67 rows
and crossed from over 24 to at most 24 in 24 passes. Confidence
gave up 16 raw accepts versus 31. In code, both removed 287 rows
and crossed that boundary in 27 passes, giving up 132 versus
176 raw accepts. A 24-row cap therefore needs evidence that a
width transition pays for those lost accepts. The observed
short-prompt replay leaves actual routes, subsequent passes
and serving latency unmeasured.

Lowering only the second-position cutoff from 0.30 to 0.225
would retain 86 more proposal rows and recover 30 raw accepts
in the two C8 prose traces. The replay still crosses down to
24 target rows in 30 passes, versus 34 at 0.30. In C8 code it
retains 20 more rows and recovers eight raw accepts. At the
observed raw committed-token rate, the recovered accepts can
pay for roughly 3.4 ms per restored prose row and 3.0 ms per
restored code row. Both repeats used the same short prompt set
and the replay keeps the original round boundaries.

The staged `DGPP_DSV41_BATCH_SOFT_SECOND=1` candidate uses 0.225
at the second-position early stop, confidence-first scoring
bound, and final offer decision. Deeper positions keep 0.30.
Compare it with two 0.30 controls at minimum one on one binary,
with lookup and grammar injection disabled. Use short C1/C4/C8,
short mixed and warm 32K mixed batches, and tool turns. Measure
whether work moves from extra verification passes into the
retained rows, and account for expert reads before choosing a
default. The first treatment stopped during startup verification
because the rank receipt omitted the cutoff variable. The retry
requires an explicit value in every rank receipt and reuses the
same executable and prompts. Treatment performance remains
unmeasured.

### Price each proposal against its expert demand

The separate two-rank residency trace records the target rows
for each request and the cold experts at each layer. Replay a
shorter prefix against each observed feed, retaining that
pass's original residency. Every route and request order
matched across ranks. The verification counters count judged
proposals up to rejection. The route trace also includes the
suffix rows the target computed beyond the rejection.

In the second C8 repeat, capping the feed at one proposal per
request would remove every shared-expert launch wider than
16 rows. It also reduces distinct routed expert visits by
23% for prose and 35% for code. Cold expert visits drop
from 1,273 to 957 for prose and from 531 to 260 for code
on each rank. Holding round boundaries fixed, the lost
accepted tokens require 35–36 ms of engine saving per pass
to break even for prose and 84–87 ms for code. A two-proposal
cap keeps almost all wide shared launches at C8. Its
break-even savings are about 7 ms for prose and 44–47 ms for
code. These are trace replays. Future routes, cache contents
and round boundaries can change.

The queued warm 32K diagnostic records confidence, target
verdicts and expert routes together on the mixed 128-, 384-
and 768-token workloads at C1/C4/C8. It compares prefix
confidence and position order under equal row budgets,
preserving unscored offers. The comparison records which
policies remove unique experts and cold reads while retaining
observed accepted tokens. A serving bracket is still needed
to measure the selected policy's throughput.

### Use confidence before reading the Markov head

The 48-row C8 trace spent roughly 4 of the 5.3 ms between draft and
target on scoring. For an eager batch chain step, the preceding
confidence logits bound the current logit that can clear the existing
prefix-survival test. Compute that bound on the host while preparing
the step, then run the current confidence kernel before the row-major
Markov kernel. A group that cannot survive can take the existing
inactive-row copy path. The host still decides whether each proposal
survives after the same stream synchronization. Grammar groups retain
their scoring, as do the scalar, captured and packed Markov paths.

One skipped group avoids addressing about 33 MB of Markov coefficients
per rank. At 273 GB/s, two to six skipped groups would save 0.24–0.72 ms
per pass if each would have read those bytes from memory. L2 reuse,
host bound computation and the changed kernel order can reduce that
saving. The host bound test checks that every position the scheduler
would keep clears the gate. The native CUDA fixture passed. The
serving bracket holds inactive-row handling and minimum depth
constant.

The confidence-first bracket used executable `6f744bc796de`.
All 78 greedy outputs per leg, speculation counts and tool
results matched. Both ranks had zero process swap and identical
operation streams. Median engine decode for ordinary, confidence
first and ordinary again was 41.78/41.80/41.68 at C1 prose,
82.16/83.96/83.68 at C4 prose and 97.49/97.76/97.16 tok/s at C8
prose. For code the corresponding rates were 27.00/27.16/27.37,
92.65/92.88/92.71 and 133.41/134.11/130.64 tok/s. The C4 prose
pass time improved in all paired repeats against both controls
by 0.29–2.17 ms. C8 code improved in every repeat against the
closing control and in two of three against the opening control.
The C1 code median fell between controls. Measure the handoff
again before attributing the small full-pass changes to the
kernel calculation.

### Stop before scoring a guaranteed rejection

The minimum-two policy keeps the first two proposals even
when their cumulative confidence is already at or below 0.30.
The current third-position call still computes confidence and
enters the confidence-first Markov kernel. A third conditional
probability is at most one. The existing cutoff therefore
cannot keep that proposal regardless of its logit. The two
forced proposals still go to the target.

`DGPP_DSV41_BATCH_DRAFT_EARLY_STOP=1` applies the existing
minimum-one shortcut at the minimum-two boundary. Reject a
provably dead group on the CPU using the already published
confidence. If every group stops, skip the chain call and its
token upload, scoring kernels, output publication and stream
join. If peers continue, the stopped groups use the existing
inactive row encoding. Grammar-controlled groups keep their
ordinary scoring. No new rank communication is required.

The vocabulary projection for the bidirectional draft block
has already run. The saving is one optional chain call per
qualifying batch, from the previous confidence publication
to the next target launch. Earlier full-width C8 measurements
put an active row-major Markov call near 1 ms. Confidence-first
already bypasses the coefficient reads on all these groups,
so that figure is an upper bound on the removed Markov work.
The savings to measure are the inactive chain and its host
join, multiplied by the observed frequency of fully stopped
batches.

The host fixture covers a forced two-position prefix and
candidate third logits including infinities and NaN. The
matched short and warm mixed comparisons keep the existing
confidence-first path and fixed cutoff on both sides. Verify
the skipped-call counts across ranks and match generated
outputs, acceptance and engine work before attributing a
decode difference. C1 is a control for this batched path.

The earlier confidence snapshots contain 48 C4 and 49 C8
prose rounds per repeat. The cutoff would remove the complete
optional score call in eight and three of those rounds,
respectively. Its reach is wider within a batch, where it
prunes 102 of 183 C4 groups and 211 of 361 C8 groups. No
complete call can be removed in the captured code rounds.

The closing control completed on executable `c0f15bcc1d36`.
Both ranks counted 2,596 pruned groups and 118 fully avoided
calls in the treatment. The worlds passed rank operation
parity and zero-swap checks. All 174 measured short and
warm outputs matched across the three arms, and all tool
checks passed. All nine short mixed cells matched decode
steps and per-position speculation. One short C4 code cell
took an extra decode pass with the same accepted proposals.
The first warm 32K repeat at each width changed speculative
work between arms.

With identical measured speculative work, median short C4
prose pass time was 0.35 ms below the control midpoint,
with one of three repeats beating both controls. Short mixed
C4 and C8 pass times were within 0.04 ms of the midpoint by
median. The same-work warm C4 repeat ran at 72.34 / 72.76 /
71.66 engine tok/s and C8 ran at 91.58 / 91.48 / 91.07 tok/s.
Per-rank process reads in that C8 repeat were 9.60 / 9.45 /
9.75 GiB. The effect varies across the matched cells. Keep
the default and use longer generations to test whether the
complete-call savings reduce the draft-to-target interval
often enough to improve decode.

### Preserve confidence gating with paired Markov weights

The packed paired kernel can reuse a vocabulary tile's Markov
coefficients for two requests. Its serving path currently applies
confidence after reading the weights. The staged candidate evaluates
confidence first, then uses the same bound as the row-major scorer.
When both groups fail, the pair skips the coefficient load. When
one survives, it keeps the existing coefficient order and the
other group's base-logit output. C1 continues through its scalar
path.

Pairing the actual group order in the earlier confidence trace,
the already-known prefix bound proves both groups are dead in
34.9% of the C4 prose pairs and 36.1% of the C8 prose pairs.
Fewer than 3% of the code pairs are proved dead at that point.
Counting pairs with no third offer gives a ceiling of about
74–76% for prose and 10–12% for code. The current confidence
kernel and the scheduler can reject more than the prefix bound
alone. These percentages are for the optional score call.

The rank-256 paired kernel's dynamic gate-array index initially
caused an 80-byte thread-local stack frame. Marking the read-only
launch descriptor `__grid_constant__` removed that frame on
SM121. The compiled candidate used 45 registers and 4,160 bytes
of shared memory per block, with zero spills. The native test
compares row-major gating, packed without gating, and packed
with gating on all-active, mixed, and all-rejected shapes.
It checks every biased logit and block maximum before timing.
The native timing and serving effect are pending.

The wider prototype shares the packed coefficients across four or
eight requests and retains the same FP32 accumulation order and
per-request confidence predicate. For C8 code, route replay of the
first three positions estimates 11.16–11.53, 5.84–5.87 and 3.00
coefficient-tile load equivalents per round for groups of two, four
and eight. The replay counts eligible groups. DRAM traffic depends on
cache reuse and how the kernel schedules those groups.

At rank 256, the SM121 compiler reports 45, 46 and 62 registers
per thread, and 4,160, 8,320 and 16,640 bytes of shared memory per
block, respectively. All three variants have zero stack and spills.
Wider groups reduce the grid size and increase per-block resource
use. The native comparison checks exact logits and block maxima on
both Sparks and brackets timings in forward and reverse group order.

### Publish batched draft candidates without downloading full rows

Join archived Markov calls to the same-stream confidence kernel,
full FP32 logit copy, and host stream return. Follow only calls
with a verified next chain-token upload. In the short and
long-context captures, the full-logit copy takes about 18 µs
at C4 and 35 µs at C8 per rank. The host interval from stream
return to the next token upload is 97–119 µs at C4 and 140–178 µs
at C8. That interval includes output materialization, token
selection, distributed picking, and launch preparation. End of
chain calls are outside this sample.

The existing `DGPP_DSV41_DRAFT_CANDIDATES=2` path emits an exact
winner per 1,024-vocabulary-entry tile. For a 64,640-token
rank slice at C8 this changes the normal publication from
2,068,480 bytes of FP32 logits to 4,096 bytes of tile candidates.
It adds a GPU reduction and keeps the existing grammar fallback
for rows whose best candidate is forbidden. The candidate
comparison holds Markov order, confidence cutoff and early-stop
mode fixed, with 128-token short and 384-token warm 32K
cohorts. Measure whether the reduced copy and CPU scan bring
forward the next token upload or the target pass. The archived
host interval includes work both modes still need to perform.

### Pair the EXL3 query and KV projections

The query and latent KV projections consume the same hidden
rows. A grouped launch keeps each projection's rotation,
scales, reduction order and output. The norms-only control
keeps the two original projections and uses the same fused
normalization and KV RoPE as the grouped path.

The CUDA fixture from the serving build matched output bits
at seven widths from one through 64 rows.
The projection pair took 18.60 µs instead of 28.62–28.63 µs
at four rows, and 47.47 µs instead of 63.76–64.82 µs at 48 rows.
Over 40 sites, transferring the full difference to the graph
would save 0.40 and 0.65–0.69 ms per target pass, respectively.
The fixture measures the pair before normalization and before
the dependent `wq_b` projection. A separate graph-node capture
compares ordinary, norms-only and grouped through `wq_b` on
both ranks, grouping by request concurrency and exact target
width. It measures when the next projection can start and
whether its duration absorbs the producer's saving.

The matched serving bracket on `5fea7b54f871` preserved 78
greedy outputs per leg, decode steps, speculation counts and
all four tool results. Each rank held zero process swap and
the operation streams matched within every leg. Both ranks
logged the grouped dispatch. Median engine decode was:

| Workload | Opening | Norms only | Grouped and fused norms | Closing |
| --- | ---: | ---: | ---: | ---: |
| C1 prose | 41.88 | 41.68 | 41.83 | 41.83 |
| C4 prose | 83.47 | 83.54 | 83.77 | 83.09 |
| C8 prose | 95.82 | 96.15 | 97.29 | 96.83 |
| C1 code | 27.24 | 27.32 | 27.18 | 26.90 |
| C4 code | 92.90 | 92.62 | 88.38 | 92.87 |
| C8 code | 133.89 | 133.37 | 134.42 | 131.90 |

Grouped C8 prose was 0.40–0.68 ms per pass faster in every repeat
against the closing control. Against opening, two repeats slowed
by 0.14–0.24 ms and one improved by 2.22 ms. The middle C4
code repeat added about 7.1 ms per pass against both controls
with identical process read bytes, while the other two paired
repeats were faster. These are cell-level counters that include
prefill. They cannot distinguish time spent reading the same
bytes from time spent waiting for GPU consumers. The grouped
path stays opt-in while the handoff trace is pending.

The two-rank handoff capture matched all 13 outputs, decode
steps and total speculative work across ordinary, norms-only
and grouped modes. The three captured cohorts issued zero
process reads in all arms. At widths present in all three
arms, weight each width's median by the smallest graph count
across arms. This gives 24, 24 and 20 matched-width graphs
per rank at C1, C4 and C8, respectively.

| Grouped gain over norms-only | C1 | C4 | C8 |
| --- | ---: | ---: | ---: |
| Through norm and RoPE, µs per layer | 6.08–6.28 | 7.03–7.70 | 10.12–10.21 |
| Through dependent `wq_b` completion, µs per layer | 0.01–0.96 | 1.60–4.55 | 3.72–5.52 |

At C1, the grouped path starts `wq_b` 5.6–6.0 µs earlier,
while median overlap with the L2 prefetch kernel grows by
4.8–5.7 µs. Its median `wq_b` duration grows by
4.2–5.1 µs. At the common C8 width of 25 rows, the median
prefetch overlap is zero in both modes, while `wq_b`
still runs 3.8–4.9 µs longer. The recorded side-stream
overlap can explain part of C1's loss and does not explain
the C8 change by itself. A targeted follow-up needs the
same `wq_b` weight-cache state in both modes or an L2
access measurement. The captured C8 gain through the
consumer is about 0.15–0.22 ms per 40-layer pass.

### Compare admission scheduling on the optimized path

The earlier pure-prefill and mixed-prefill comparison had one
staggered cohort per setting. Repeat three cold staggered cohorts
per leg with the same adaptive drafting and both projection read
modes. Compare the one- and sixteen-quantum prefill-first policies
with mixed execution enabled by setting the quantum cap to zero.
Enable early admission on all legs. Include a closing control and
the two-turn tool workload. Report the measured joint interval
separately from pure prefill and pure decode so it is counted once.

In the first two legs, each cohort started four code streams and
submitted four long readers after every incumbent had emitted four
visible updates. Each cohort computed 27,518 prompt tokens cold.
Moving from one to sixteen quanta changed median cohort completion
from 26.62 to 26.70 s, newcomer first-token latency from 17.21 to
16.23 s, and the longest incumbent update gap from 2.76 to 16.32 s.
All three incumbent-gap comparisons went in the same direction,
and all 24 greedy outputs matched. Both legs used executable
`3a0e68216b6d`, ran without rank swap, and replayed matching
operation streams across ranks. The tool checks passed in both
legs. Mixed execution preserved all 24 outputs and passed the
tool fixture. Relative to the opening one-quantum control, it
shortened the median incumbent gap from 2.76 to 2.28 s while
increasing median cohort completion from 26.62 to 28.39 s.
The cohorts used 13 mixed passes each and spent a median 18.29 s
in joint execution. Over the complete leg, including the tool
fixture, each rank staged 139.52 GiB of prefill expert weights
under mixed execution versus 127.00 GiB in the opening control.
Decode expert staging remained near 35.7 GiB. Prefill expert
layer calls rose from 1,140 to 1,700. These world totals include
both workload types. The closing one-quantum control staged
127.01 GiB per rank across 1,140 prefill expert layer calls and
reproduced the opening times. Mixed execution took an extra
1.53–2.15 s in every paired cohort across both controls.
All 72 comparison outputs matched the opening control.
Tool completion times were 22.11, 21.79, 22.20 and 22.06 s in
run order. Keep one quantum for staggered arrivals on this
configuration. Smaller busy quanta offer a separate way to
shorten the gaps while retaining separate prefill and decode.

Merging visible updates from all four incumbents confirms the pauses
were shared across streams. In the one-quantum opening and closing
controls, the median longest shared gap was 2.76 / 2.81 s while the
new readers awaited their first tokens, and 0.25 s after the last
reader delivered one. Both controls had seven shared gaps longer
than one second during reader prefill. Deferring for sixteen quanta
concentrated the silence into one 16.11 s gap. Mixed execution had
eight gaps longer than one second, with a longest shared gap of
2.28 s. These client timings locate when the delivery pauses occur.
They include response delivery and measure a different interval
from the engine's decode-pass time.

The one-quantum limit preserves decode opportunities but the cost
of a 4,096-token prefill quantum still determines the longest gap.
Test the existing decode-gap controller at a soft two-second
target, starting with 2,048 rows beside decoders and retaining the
4,096-row cap without them. At the observed 0.60–0.72 ms per prompt
token and roughly 0.16 s per decode pass, that predicts a 2,048-row
busy quantum and a gap near 1.4–1.6 s once the controller learns the
cost. Extra walks can reread weights and reduce prefill throughput.
On the same binary compare the fixed policy before and after the
treatment, preserving one-quantum scheduling and measuring both
ranks' phase read volume alongside per-stream gaps and completion.
The target is soft and startup or a single costly pass can exceed it.

The opening control and the two-second treatment completed on
`3a0e68216b6d` with all 24 cohort outputs matching, both tool
fixtures correct, zero rank swap, and matching operation streams.
Median longest per-stream gap fell from 2.80 to 2.15 s.
While all four incumbents were active and readers awaited their
first tokens, the longest shared pause fell from 2.80 to 1.59 s.
The sum of time beyond the first second of each shared pause
fell from 9.58 to 2.92 s. Median reader TTFT rose from 17.22 to
20.48 s and cohort completion from 26.78 to 31.39 s.

Each repeat finished 3.03–5.55 s later and read an extra
10.68–19.62 GiB on each rank. The complete-leg counters,
including the tool cohort, locate the extra bytes in prefill
expert staging. Prefill layer calls went from 1,220 to 2,320
and staged weights from 127.20 to 176.40 GiB per rank. The
miss probability per distinct expert visit fell from 5.51% to
4.06%, while the extra walks raised total visits from 308,005
to 577,652. Decode staging fell from 35.79 to 34.03 GiB and
Engram reads were slightly lower. The treatment started its four
readers at 512 tokens each in the first repeat and 256 each in
the next two, compared with 1,024 each in the opening control.
The closing 4,096-token control matched all 24 outputs and
returned to 26.67 s cohort completion, 17.20 s reader TTFT,
and a 2.76 s longest shared pause. It took 16.57 s of prefill
in the median cohort and read 37.38 GiB per rank, compared
with 16.74 s and 37.52 GiB in the opening control. Both
ranks stayed at zero swap and matched operation streams.

Test a fixed 3,072-token budget while decoding, with 4,096
tokens available once the decoders retire. Prefill-first currently
uses the idle budget in both cases. The opt-in scheduler change
uses the configured busy budget beside decoders and retains the
shared budget semantics on DeepSeek. Keep the one-quantum policy
and hold the decode burst, speculation and early admission
settings constant. A proportional estimate from the warm control
puts the longest shared gap around 2.1–2.4 s, depending on the
fixed cost and SSD traffic per walk. Additional walks may still
cost more than the smoother delivery is worth. Verify both modes
with a host scheduler fixture, then measure matched staggered
cohorts, grouped prefill work, I/O and tool completion on one binary.

The 4,096 / 3,072 busy / 4,096 bracket on `baa185843b23`
(source base `f5695755`) preserved all 72 cohort outputs, used
zero cached prompt tokens, passed the three tool checks, and
finished with matching rank operation streams and zero swap in
each leg.

| Median across three staggered cohorts | 4,096 | 3,072 busy | 4,096 repeat |
| --- | ---: | ---: | ---: |
| Longest pause shared by incumbents, s | 2.798 | 2.220 | 2.771 |
| Median reader first token, s | 17.321 | 18.603 | 17.174 |
| Cohort wall time, s | 26.794 | 27.783 | 26.603 |
| Engine prefill, s | 16.641 | 17.581 | 16.508 |
| Engine decode, tok/s | 100.40 | 99.09 | 100.60 |
| Tracked prefill advances | 8 | 12 | 8 |
| Rank-zero cohort process reads, GiB | 37.39 | 41.65 | 37.38 |

The smaller budget cut the longest shared pause by 0.53–0.71 s
in all six pairs, within the predicted range in both later
repeats. It added 0.98–1.30 s to cohort wall time and 4.13–4.27
GiB of process reads per rank. It also increased the median
number of pauses over one second from seven to nine. Keep
4,096 for throughput on this workload. Treat 3,072 as a latency
trade-off for existing streams.

The opening control's three cohorts each used eight tracked prefill
advances for 27,312 reader tokens. At the 4,096-token cap, seven
advances could hold those rows if readers were ready together and
their cursor cuts allowed it. The scheduler offered 29,056 tokens
across the eight advances. Of the unused budget, 314 tokens had no
remaining prompt assigned to that reader and 1,430 were available
but were computed in a later advance. At 3,072 busy the corresponding
counts were 416 and 6,192. Grouped prefill clamps each reader's
share at its next cursor cut, which can include a fixed model-grid
boundary. To test whether some of the unused budget can be reassigned,
record each member's distance to its next cut and the workspace
limit before changing the allocation.
Preserve the cuts, reader progress and rank operation order. A
successful replay must remove a full advance or measurably reduce
expert reads. Filling more rows in one advance alone can simply
move the same work between advances.

The follow-up trace on `9be68aadf6de` matched all 24 outputs and
performed 27,312 reader tokens per cohort at zero prefix hits and
zero rank swap. Matched rank traces within each cohort limited
local donation to 128 extra rows at 4,096 and 256 at 3,072.
The tighter cap again took twelve walks instead of eight. It
shortened the longest shared pause by 0.55–0.67 s and added
1.08–1.40 s of cohort wall time and 4.13–4.25 GiB of process
reads per rank across three pairs.

At 4,096, the final group ran 211 rows in 0.56–0.61 s from
dispatch planning to admission publication. The three tails were
126, 26 and 59 tokens. The 3,072 arm's matching operation journals
confirmed that the end cuts for all four readers were actual
snapshots at positions 4,736, 5,632, 6,144 and 10,496.
In bounded prefill, a snapshot closes the reader's span, runs
the decoder over its carried window, advances draft state and
captures position-specific state before later rows proceed.

A whole-cohort integer replay allowed any aligned share that
advanced each unfinished reader each walk without crossing a cut.
The minimum was eight walks with a fixed 4,096 cap and ten
with 3,072. Removing just the 4,096 and 8,192 grid cuts left
both minima unchanged. At 3,072 a ten-walk schedule exists
with each reader within 256 tokens of its equal share over the
first five walks. This is an opportunity for cut-aware planning
when trading throughput for smoother decode, with no confirmed
serving gain yet. Retain the snapshots and keep the 4,096
throughput policy as the control.

### Yield a decode burst when its active batch shrinks

The prefill-first scheduler reserves eight decode passes when it
has a full eight-request batch and unfinished readers. If several
decoders finish during that burst, the remaining passes currently
run at the smaller width before the next reader quantum. At about
0.15 seconds per partial-batch pass, up to seven such passes could
delay the reader's next quantum by around one second. Total
completion still depends on how many weights and reads the
changed grouping causes.

`DGPP_SCHED_RECHECK_DECODE_BURST=1` rechecks the live width before
each reserved pass and returns to prefill-first scheduling as
soon as the width falls below the original threshold. The decision
uses replicated request state. The host fixture checks that a full
continuation runs, four decoders finish, and the next tick advances
the reader. All 160 scheduler host tests passed in both modes.
The queued serving test starts eight short and long code streams,
then admits four long readers. Compare time to their first tokens,
incumbent gaps, complete cohort time, output parity and reads per
rank. The treatment must report the width drop on both ranks.

The bracket on `19e0fc7a91b4` triggered the yield with four,
five and six ready requests, leaving three reserved passes
each time. Both ranks recorded the same decisions. All 36
outputs matched both controls, tool checks passed, and each
world closed with identical operation streams and zero swap.

| Median across three cohorts | Off | On | Off repeat |
| --- | ---: | ---: | ---: |
| Reader first token, s | 17.997 | 17.701 | 17.959 |
| Longest incumbent output gap, s | 2.805 | 2.822 | 2.722 |
| Cohort wall time, s | 25.950 | 25.961 | 25.897 |
| Engine prefill, s | 16.880 | 16.881 | 16.806 |
| Engine decode, s | 9.043 | 9.054 | 9.052 |
| Process reads per rank, GiB | 36.29 | 36.55 | 36.26 |

Readers saw first tokens 0.250–0.317 s earlier in every
paired comparison. Each treatment cohort had the same
number of decode passes as its controls. The longest
incumbent gap grew by 0.003–0.100 s, and the treatment
cohorts took up to 0.073 s longer. This trades a little
incumbent latency and read traffic for earlier first tokens
when an eight-request burst shrinks during prefill. Retain it
as a scheduling option for that latency trade-off.

### Defer victim scoring after a fully resident route

On an all-resident target layer, hit accounting records the real
request owners and checks the published expert bindings. The ordinary
policy then scans all 384 experts for expired history and possible
victims, though the resident packet cannot promote anything.
`DGPP_EXL3_FAST_HIT_ACCOUNTING=1` expires the touched histories and
leaves other expiry to the next promotion decision. It still protects
padding routes. The existing decode-frequency policy retains its
full scan because it advances every expert's history each pass.

A local CPU screen using synthetic 4-, 24- and 48-row resident routes
saved about 0.73, 0.60 and 0.34 microseconds per layer. This gives
an order-of-magnitude estimate of 14–29 microseconds of host work
across 40 hit layers. Some of that work overlaps the GPU. A paired
Sparks diagnostic uses the existing per-pass hit and graph-tail
timers to see what remains exposed. The host fixture verifies that
deferred expiry, repeated owners and padding produce identical
physical residency and revisions on later misses.

The ordinary / fast / ordinary legs used executable
`8776136aba26`. Both comparisons matched all 39 greedy outputs.
Each rank had zero swap and the operation streams matched. The
logs accounted for all 603 engine decode steps per leg. Mean
target widths were about 4, 12 and 23 rows. The table gives
medians across three prose repeats in run order.

| Concurrency | Rank 0 hit time per pass | Rank 1 hit time per pass | Engine decode |
| --- | ---: | ---: | ---: |
| C1 | 122 / 28 / 99 µs | 146 / 36 / 96 µs | 41.52 / 41.75 / 41.81 tok/s |
| C4 | 236 / 128 / 180 µs | 176 / 132 / 199 µs | 83.49 / 83.35 / 83.29 tok/s |
| C8 | 412 / 422 / 624 µs | 463 / 311 / 414 µs | 97.04 / 95.87 / 96.96 tok/s |

Across all three legs, only one pass recorded accounting after
graph completion, a 5.08 ms interval on rank zero in the opening
C4 cohort. The
CPU timers include residency binding and route checking. Work
counted before graph completion can still delay a service release
on a miss. Read traffic and exact target widths varied slightly
between some repeats. The CPU gain is consistent at C1 and C4.
C1 and C4 throughput stayed between the control medians and the
C8 median was lower than both controls. Leave the shortcut opt-in
for this deployment.

### Select only the victims a promotion batch can use

The cache currently sorts every eligible victim when a layer
can promote an expert. Rank victims coolest first with the
reverse of the existing score and expert-ID comparator, and
select only as many as there are promotion candidates. This
preserves the ordered physical-slot swaps and excludes every
victim the original loop could never reach.

A paired x86 replay of both live rank traces matched every
ordered promotion, every resulting revision, and all final
physical locations across 20,960 updates per rank. In each of
three repeats on each trace, the 3,890 miss-bearing decode updates
saved about 16 ms of aggregate host time, or about 34 µs when
averaged over the trace's 477 target passes. The replay ran no
reads or copies. Serving headroom is limited to the CPU time
that remains exposed before release. Prefill savings were
0.3–2.6 ms across 1,880 updates. The native timing and serving
comparison remain pending.

### Follow an expert miss through the target gate

The layer trace measures from the start of one target layer to
the next, which includes the resident experts and the TP fold.
The resident-only GPU node trace has no long gate intervals.
Capture miss-bearing C1, C4 and C8 code on both ranks with CPU
`pread` and CUDA graph nodes in the same rank-local timelines.
Use coalesced per-expert records so the first read return can be
treated as a complete expert only when the run's counters confirm
every load coalesced.

Pair each graph's route packet with its resident gate and identify
the service-stream work before the gate releases. Measure packet
to first read, resident overlap, first ready to service, and
last service activity to release. Partition time at the gate into
service GPU activity, read activity alone and intervals with
neither. The last category can include CPU scheduling, launches
and untraced stream operations. Compare per-rank distributions and
retain any unpaired gates. This distinguishes where to shorten
reads, change the ready-wave launch, or move the release earlier.

The two-rank capture accounted for 418 expert reads per rank
inside 44 target passes. Whole-run counters confirmed 974 of
974 expert loads coalesced on each rank. The OS runtime export
omits read sizes. Expert reads were attributed to the cohort of
eight persistent reader threads whose cumulative read times
separated them from the next busiest reader by 3.69× and 4.13×
on ranks 0 and 1. Concurrent Engram reads were excluded.

| Concurrency | Single-read layers per rank | Median resident overlap | Median gate wait | Median read activity alone during gate |
| --- | ---: | ---: | ---: | ---: |
| C1 | 76 | 0.75 ms | 1.79–1.90 ms | 1.37–1.46 ms |
| C4 | 118 | 1.73–1.77 ms | 0.91–0.96 ms | 0.47–0.54 ms |
| C8 | 87 | 2.65–2.69 ms | 0.37–0.41 ms | 0 ms |

Ranges span the two rank medians. On C8 layers with two
reads, the median read activity alone during the gate was
0.73–0.98 ms. On single-read layers, the first read started
0.37–0.46 ms after the route packet finished. Gate release
followed the last service activity by about 3 µs.

The host runtime trace places most of the packet-to-read
gap after job publication. Correlate the target graph launch
with its engine thread, then match the unique condition-variable
broadcast and the first reading worker's wait return in the
interval. Single-read matches were 76/76 per rank at C1,
112/118 and 111/118 at C4, and 70/87 and 62/87 at C8. Median
packet-to-broadcast was 8–11 µs, broadcast-to-wait-return was
340–409 µs, and wait-return-to-read was 12–22 µs. A wait
return includes mutex reacquisition, and tracing may affect
scheduling. Both Sparks report a 433 µs exit latency for their
deepest CPU idle state. That gives a testable cause for the
wakeup delay.

The matched serving experiment holds a 100 µs CPU idle-latency
request only for the middle leg and only while the client runs.
The model, binary and exact routing stay fixed. Both ranks
must show the limit and stop entering their deepest idle state
during the treatment. Closing the request restores the prior
limit. If the wait return moves to 50 µs from the broadcast
and the reads themselves retain their durations, the observed
single-read layers alone predict about 1.8–1.9 ms per C1 pass,
1.8–2.2 ms per C4 pass, and 0.4 ms per C8 pass per rank.
These are modeled local savings. The peer, SSD and thermal
behavior can change the measured service result.

Extending the saved replay to layers with multiple simultaneous
reads raises the two-rank estimate, especially at C4. At a 50 µs
broadcast-to-wait-return cap, the modeled means per pass are
2.49–2.51 ms at C1, 3.54–3.58 ms at C4 and 0.67–0.68 ms at
C8 across two peer-arrival estimates. The corresponding 100 µs
replay gives 2.18–2.20, 3.15–3.19 and 0.59–0.60 ms. The replay
advances each matched reader's observed queue together, holds
I/O and GPU durations fixed and clips the saving to the part of
the read tail exposed after resident work. It credits no change
to unmatched readers. The 100 µs operating-system request
constrains CPU idle-state exit latency. The replay instead caps
the complete wait-return interval, which also includes scheduler
and mutex time.

The normal / 100 µs / normal bracket on `8776136aba26` from
`f5695755` preserved all 78 outputs per leg, decode pass and
row counts, and per-position speculative work. All inputs
were prefix-cold. Both ranks had zero swap and matching
operation streams. The limit suppressed every observed LPI-3
exit during treatment, from 356,545 and 335,737 in the opening
control. Closing its file descriptors restored both prior
requests, and LPI-3 exits returned to 356,017 and 334,251.

| Median engine decode, tok/s | Opening | 100 µs | Closing |
| --- | ---: | ---: | ---: |
| C1 prose | 41.86 | 41.89 | 41.78 |
| C4 prose | 82.10 | 83.58 | 83.31 |
| C8 prose | 96.67 | 96.65 | 97.11 |
| C1 code | 27.33 | 27.29 | 27.01 |
| C4 code | 91.69 | 92.71 | 92.37 |
| C8 code | 132.36 | 133.03 | 133.45 |

C4 prose improved against both controls in all three repeats,
including a 0.72–1.23 ms/pass improvement in the read-free
phase. C4 code improved against both in one of three repeats.
C8 prose and code each had one repeat faster than both
controls and one slower than both. Of 36 paired comparisons,
25 had equal nonzero process reads, six had zero and five
had different bytes. The measured condition changed idle
states across the host, and the read-free improvement shows
that the C4 result cannot be assigned to expert-read wakeups
alone. Keep the normal idle setting for general serving.
To isolate the wait, compare packet publication through first
and last read completion on matched instrumented routes.

The same trace identified all seven other readers returning
from their waits in each of 507 matched single-read layers
across both ranks and all three widths. That is 3,549 wakeups
without a read. The median layer had no other return before
the winning worker started its syscall. Reducing notifications
targets CPU activity. The timing gives little evidence that the
other workers generally held up the first read.

The queued notification-count candidate wakes one worker per
available decode job when fewer than eight jobs are ready. A
split expert counts as three jobs. Prefill and full reader
groups retain broadcast. The fixture checks repeated single
experts and read-error drain with both projection schedules.
The serving bracket measures C1, C4 and C8 at the normal CPU
latency setting and records per-rank work and read counters.
The first reader may wake later without the other workers
racing to claim the job, so a reduction in wakeups needs a
matched latency check. Both servers expose per-core CPU
latency constraints, which could support a narrower follow-up
if the global QoS result is favorable.

The matched broadcast, counted-notification, broadcast bracket on
`c0f15bcc1d36` completed 18 phases per arm. All outputs and exact
decode work matched, with zero swap and identical within-arm rank
operation streams. Each rank reported 9,332 uses of counted
notifications in the treatment. The two live controls used broadcast.

| Median engine decode, tok/s | Broadcast | Counted | Broadcast repeat |
| --- | ---: | ---: | ---: |
| C1 prose | 39.19 | 41.61 | 41.82 |
| C1 code | 27.02 | 25.84 | 27.17 |
| C4 prose | 83.55 | 82.60 | 83.52 |
| C4 code | 92.32 | 88.60 | 92.50 |
| C8 prose | 97.14 | 96.19 | 95.44 |
| C8 code | 133.20 | 129.62 | 132.69 |

Every code repeat was slower against both controls. C1 and C4 code
read the same bytes in all pairs and took 5.93–8.21 and 4.91–8.56 ms
longer per pass, respectively. C8 code took 4.65–8.31 ms longer per
pass, with phase read changes of at most 52.74 MiB per rank. A
read-free C4 prose phase also slowed by 1.03–1.32 ms/pass, so the
serving measurements alone cannot assign the whole difference to
reader wakeup. Keep broadcast for serving.

To isolate the notification mechanism, run the serving reader
against the same local 3-bit and 4-bit expert extents on each
Spark with broadcast, counted notifications, and broadcast again.
Keep both projection read modes enabled and the fill option off.
A single missing expert issues three reads, so a faster first
syscall only helps if its last projection also returns earlier
or if the next expert can become ready sooner. Measure the first
syscall, first and last ready callbacks, last syscall and process
CPU time from reader entry. Queue depth eight is a control
because both policies broadcast there. Compare back-to-back requests
and requests with an added 1.5 ms idle interval to test CPU wakeup.
Verify the actual read count, byte identity and policy for each run.
The isolated probe excludes CUDA work and TP2 folds. Use the
uninstrumented serving comparison to judge any critical-path gain.

The completed isolated fixture verified matching extents and
payloads for 768 paired cases per Spark. Counted notifications
were slower than both broadcast controls to the first syscall
in 486 and 493 cases and to the last ready callback in 437
and 421 cases. First-read wins were 154 and 139. Median
process CPU time improved against at least one control on
each Spark. The delayed readiness supports retaining
broadcast on the critical path.

#### Group neighboring experts in a single direct read

A replay of the two-rank residency trace reconstructed each cold
expert from the incumbent placement policy. Both ranks agreed on
every missing set and all measured phase assignments. Keep parallel
projection reads for one or two decode misses and use each routed
prefill site as the boundary for its reads. A layout learned from the
first decode repeat kept up to four adjacent experts per file call
and removed 7.5–8.6% of modeled C8 decode calls in the second repeat.
C4 removed 2.2–2.5%. Decode repeats reuse the same prompts.

For prefill, learn the order from the other two concurrency settings
and replay the remaining setting. The cohorts use different prefix
nonces on the same source excerpts. When restricting the model to
4-bit experts, whose payloads are multiples of 64 KiB, grouping up
to four removed 25.1%, 37.3% and 34.2% of modeled file calls at C1,
C4 and C8. The layout model puts selected adjacencies in the same
shard, independent of the current file boundaries. It keeps byte
volume fixed and does not estimate consumer readiness. Arbitrary
3-bit vector joins have 16 KiB remainder at an expert boundary.
They need contiguous destinations or separate reads on this host.

Read the current rank image headers before changing the pack. Reuse
the existing direct-I/O alignment checks, and compare single and
grouped submissions on the same offsets through the first ready
expert and the last completion. Larger groups can hold a ready
expert behind other reads. The earlier MXFP4 comparison removed roughly
three quarters of file calls with four-record groups while slightly
slowing cold prefill. The EXL3 replay alone gives no throughput credit
for fewer submissions.

Physical headers from both current rank images put the
unrepacked limit much lower. Four-expert groups save at most
0.09% of calls in the second C8 code repeat and 0.40% in prose.
Requiring aligned group sizes reduces prose to 0.04%.
Aligned prefill groups save 3.79%, 5.10% and 4.91% of calls
at C1, C4 and C8 in the replay. Both ranks agree. These
counts do not justify coalescing decode reads in the current
file order.

#### Submit expert projection reads without waking workers

A separate isolated read probe submits the same direct expert
reads through native Linux asynchronous I/O from the submitting
thread. This removes the wait for a userspace reader to start
the system call. Compare first and last ready times for one,
two, four and eight exact, aligned expert extents versus the
existing coalesced worker pool, with an opening and closing
control. The probe uses anonymous locked memory. Serving would
still need to check CUDA-registered destinations, error drain,
completion overlap and peer behavior before choosing a backend.

On both Sparks, the isolated probe read identical sampled
bytes in all 24 pairs at each queue depth. Relative to the
faster matched control, the median single-expert completion
improved by 246–324 µs. At queue depth eight, the first
completion improved by 5.13–6.59 ms and beat both controls
in every pair. The last completion improved by 0.57–0.60 ms
and beat both in 23 of 24 pairs on each rank. The queue-eight
submission itself grew from about 15 to 350–360 µs. Earlier
first readiness only helps if the consumer can use it while
the other reads remain outstanding.

Apply the measured last-completion deltas at queues one,
two, and four to the recorded miss-bearing code passes.
Count only time beyond the resident wave and leave all
service work and peer timing fixed. The rank-local model
gives 1.91–2.22 ms at C1, 2.49–2.53 ms at C4, and
0.62–0.69 ms at C8 per pass. It excludes seven three-read
sites without a matched fixture. The trace had no eight-read
site in those phases. The model uses locked-memory I/O
measurements and cannot establish a TP2 serving gain.

The staged decode backend keeps one native AIO context per
reader and submits coalesced expert triples directly into
their staging slots. It publishes each completed expert once,
after the resident callback, then drains outstanding writes
before propagating a read or callback failure. Split
projections, wider batches and prefill continue through the
worker pool. The host fixture checked exact bytes, fallback
eligibility, callback failures, short reads, and reuse after
errors. On both Sparks, the CUDA-registered fixture passed
full GPU-visible byte checks after copying completed experts
from the mapped host buffer. It used both 3-bit and 4-bit
local extents, at queue sizes one, two, four and eight, with
four repetitions per case. Every expected native read dispatched.

The staged serving integration keeps mixed retained/cold
batches on workers and compares coalesced workers with native
AIO at the same read geometry. The paired trace model predicts
roughly 2 ms per code pass at C1, 2.5 ms at C4 and 0.6–0.7 ms at
C8. Serving needs to show that inline submission and earlier
ready callbacks reduce the TP handoff. Track per-position
acceptance, pass cost, phase read bytes and cohort wall time.

#### Separate peer arrival from time in the TP fold

Pair target collectives by graph order, verification width and
kernel launch shape across the two ranks with matching operation
streams. The graph-node trace uses multiple stream IDs, so match
each of the 40 resident gates to the following fold on its stream.
Compare the elapsed time from the previous fold's end to the next
fold's start on each rank. This uses rank-local durations and
avoids comparing timestamps between hosts. The shorter fold at
each paired boundary is a descriptive measurement. It can still
include protocol waits and GPU contention.

In the miss-bearing capture, the rank with the shorter intervening
span generally recorded the longer fold. For post-expert folds
whose durations differed by at least 50 µs, this relationship
held at 172/176, 344/348 and 411/430 boundaries at C1, C4 and C8.
Where the gate duration itself also differed by at least 50 µs,
the longer gate was on the rank with the shorter fold at 76/76,
129/131 and 48/52 boundaries. Two C8 outliers in one 38-row pass
put 24.7 and 15.2 ms into Spark-2's fold while Spark-1 spent
24.7 and 16.1 ms at the preceding expert gates. The former
included a reader signal 10 µs after the read returned, then
17.30 ms from the signal's end to the engine's condition-wait
return. The latter included a 12.46 ms read and 5.71 ms from
read return to signal entry, then 90 µs after the signal.
The two outliers have different handoffs. The trace establishes
their order but does not distinguish preemption from mutex waits.

Among single-read layers with a matching engine wait, the
worker signal is visible in 188 of 399 cases. Across the six
rank-by-concurrency cells, medians in this subset are 9.6–13.1 µs
from read return to signal entry, 7.0–8.5 µs inside the signal
and 91.0–98.9 µs from signal end to condition-wait return.
The runtime capture omits calls shorter than 5 µs, so this
subset can locate delays but cannot establish the full signal
latency distribution. Track both handoffs before changing the
notification mechanism. A faster notification alone leaves
worker preemption and late engine scheduling exposed.

Replay the visible post-signal waits with a 50 µs cap, holding
read, launch and GPU durations fixed. At each fold the later
arrival determines the modeled gain. Relative arrival inferred
from the preceding fold release or the current fold's observed
duration gives similar estimates. Removing the single ≥1 ms
post-signal outlier, the mean modeled savings are 0.18 ms at C1,
0.26 ms at C4 and 0.08 ms at C8 per target pass. Including the
outlier raises the C8 mean to 1.04 ms across 18 passes while
leaving its median near 0.05 ms. The replay assigns no savings
to unobserved signals and does not predict how often the outlier
recurs. Check wakeup latency and service tails separately when
assessing the reader QoS treatment.

The same paired fold replay puts a larger budget on waking
the reader before submission. Cap broadcast-to-reader-wait
return at 50 µs and hold syscall length fixed. Count only
confirmed single-read cases where the read was still running
at the gate. The mean modeled savings are 2.13–2.14 ms at C1,
2.35–2.39 ms at C4 and 0.50–0.51 ms at C8 per target pass.
With a 100 µs cap the estimates are 1.86–1.88, 2.09–2.12 and
0.44–0.45 ms. Ranges reflect the two peer-arrival proxies.
A different I/O submission strategy can change syscall and
completion timing, so those need direct measurement. The higher
C8 resident overlap is already hiding more of the start delay.

The older resident-only capture also shows the earlier rank
spending longer inside the fold, with no corresponding long gate.
For the new 32K/64K traces, compare matched widths and separate
post-expert and other folds before attributing context-dependent
time to transport. Reader QoS and direct AIO address different
endpoints. Check the late-read-to-engine-wakeup tail as well as
submission-to-first-read time on both ranks. Any saving in an
upstream gate and its echo in the peer's fold describe the same
critical-path interval.

#### Attribute warm 32K and 64K verification by actual row count

The two-rank capture used executable `d715d49b9c33` and cached
prefixes around 32.9K and 65.8K tokens. Both ranks stayed at
zero swap and their operation streams matched. Restrict the
comparison to complete target replays during the interval when
every request was emitting. Pair rank traces by graph order
within each request cohort before applying the steady-window
trim. There are 18/20, 13/12 and 11/10 paired graphs at C1,
C4 and C8 for 32K/64K. Target graphs occupy 88–92.5% of this
interval. Draft graphs occupy about 4.5–6.6%. At C8, 4–5.3%
is outside any traced GPU work, even with graph replay.

Holding verification width fixed, the exclusive index-selection
time grows by about 0.17 ms per pass at C1 width four,
1.81–2.38 ms at C4 widths 14–16, and 3.81–4.21 ms at C8
widths 28–31. At C8 width 31 the two rank means agree on
about 4.2 ms additional index work and roughly 1.3–1.4 ms
additional total pass time. Other stages offset part of the
index cost. Those cells have only two and four passes. Use
the result to prioritize a longer matched scorer trace.

The 64K cohorts issued less process read I/O after the 32K
cohorts had warmed the expert pool. At C4, the per-rank
whole-cohort count went from 9.93 to 2.84 GiB, including
suffix prefill. For width 15, mean exclusive device wait fell
by 33.2–35.5 ms while selection rose by about 2 ms.
These are instrumented path diagnostics with different
residency histories. The 64K pass-time advantage at C4
cannot establish a context-length throughput advantage.
Both trim windows, 100 and 150 ms per side, preserve the
large width-15 gate difference and width-31 index estimate.

The same paired replays separate projection work in the target
graph from GPU work on the cold-expert service stream. Each
row gives the rank range of mean milliseconds per target pass.
Graph projection sums include the shared expert. The three gate
columns partition each service gate, counting intervals with
both reads and service GPU work in the GPU column.

| Context and concurrency | Graph projections | Cold projections | Gate with read only | Gate with service GPU | Gate with neither traced |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32K C1 | 24.63–24.64 | 1.21–1.23 | 19.41–20.18 | 2.59–2.62 | 2.36–2.37 |
| 64K C1 | 24.58–24.62 | 0.69–0.70 | 10.80–11.19 | 1.29 | 1.44 |
| 32K C4 | 71.37–71.72 | 5.05–5.06 | 33.25–35.39 | 7.55–7.64 | 3.91–6.11 |
| 64K C4 | 72.06–72.25 | 1.68–1.69 | 6.85–7.41 | 3.03–3.08 | 1.35–1.52 |
| 32K C8 | 115.08–115.23 | 3.85–3.88 | 5.80–6.92 | 5.24–5.32 | 1.18–1.48 |
| 64K C8 | 116.10–116.29 | 2.26–2.31 | 1.63–2.02 | 3.36–3.41 | 0.65–0.79 |

All service layers and attributed expert-reader syscall counts
match between ranks in these paired replays. The eight contiguous
expert-reader threads are separated from the next reader thread
by 13.5–14.3× in aggregate syscall time. Individual calls can
read one projection or a whole expert. Read-only gate time
measures time spent waiting with a read syscall in flight,
including kernel and scheduling costs. These are rank-local
gate measurements. Cold projection time is part of service GPU
time and any waiting at the peer's fold overlaps the same work.

The 32K C4 load gives the reader changes a substantial exposed
interval to test. In the later C8 64K cohort, resident and shared
projections remain the larger execution target. Even eliminating
the measured read-only portion of every C8 64K gate would reclaim
only about 2 ms per rank per pass at these observed hit rates.

Pair each gate with its next TP fold to compare intervention sizes
at the same boundaries. Split the service GPU interval at the last
cold output. The subsequent complete triples of 3-bit or 4-bit
payload copies are cache promotions. Shorten the measured category
by the stated fraction on each rank, leave the other categories
fixed, and take the later arrival. The two arrival estimates,
elapsed work since the previous fold and negative current fold
duration, agreed within 0.06 ms/pass for these interventions.

| Context | Concurrency | Cut read-only time by 25% | Remove active promotion copies from gate |
| --- | --- | ---: | ---: |
| 32K | C1 | 5.33 ms/pass | 1.19 ms/pass |
| 64K | C1 | 2.94 ms/pass | 0.49 ms/pass |
| 32K | C4 | 9.29 ms/pass | 1.98 ms/pass |
| 64K | C4 | 2.08 ms/pass | 1.20 ms/pass |
| 32K | C8 | 1.88 ms/pass | 1.09 ms/pass |
| 64K | C8 | 0.54 ms/pass | 0.91 ms/pass |

These are fixed-work sensitivity estimates. A read backend can
change completion order, and moving a copy out of the gate can
add pressure alongside the next layer. The C4 32K result applies
to the observed read-heavy cohort. The warm C8 64K case exposes
more potential in resident execution and promotion than in a
modest improvement to SSD reads.

#### Extend tiled scoring at the three plain index sites

The four-row graphs already use `score_plain_tiles_kernel`
at all three plain index layers. At wider verification widths
the existing dispatch falls back to scalar DSA, which scores
groups of eight rows. The 15-row graphs run six
`select_decode_kernel` launches across the three sites.
Together those take 2.11–2.14 ms at 32K and 3.89–3.92 ms
at 64K. At width 31, 12 launches take 4.48–4.51 ms at 32K
and 8.29–8.30 ms at 64K. These are sums of kernel durations.
The scalar path's growth accounts for about 3.8 ms of the
4.2 ms increase in exclusive index time at width 31.

Test the existing tensor-core plain scorer for 7–48 rows
paired with the established one-CTA-per-row radix selector.
Sequence groups of at most eight through scoring and selection
to fit the existing full-width DSA key workspace. The 4–6 row
cluster path uses the same scoring and selection as before.
If the new path cuts a quarter of the measured 64K scalar
interval through selected IDs ready, the forecast is about
1 ms at width 15 and 2 ms at width 31 per target pass. Measure
score plus selection together because the radix pass may absorb
part of the scorer's gain.

The queued bracket first checks graph replay against the
scalar IDs and counts at uneven widths, disjoint page tables,
masked rows, and ties. Then compare 32K/64K scorer-plus-selector
time at widths 4, 15 and 31, and run the short and warm serving
brackets at C1/C4/C8. Tensor-core accumulation can move
near-tied keys, so serving output and speculative work must
be verified independently. CUDA and serving results are pending.

### Move cache promotion out of the expert gate

When a cold read finished after the resident wave, the engine
took a median 99–107 µs to return from its completion wait on
matched single-read layers. It took another 8–9 µs to call CUDA,
then 11–16 µs for service work to appear on the GPU. The same
idle-latency trial can show whether shorter wakeups help this
second handoff.

The gate also waits after the last expert output. On both ranks,
all 344 captured service layers included post-output promotion
copies. The common three-copy sequence moved 8.44 MiB from
mapped scratch into resident storage in about 148 µs, then the
gate opened at about 157 µs from the last output. The copy time
on the path was 1.16 ms per C1 pass, 2.03–2.08 ms per C4 pass,
and 0.87 ms per C8 pass. The trace identifies the mapped-source
copies as host-to-device even though the service submits the
device alias to CUDA.

The two-rank trace separates transfers from the gaps before,
between and after them. Active copies account for roughly
93–94% of the interval from the last cold projection to gate
release. The first and intermediate gaps together cost
0.054–0.059 ms per C1 pass, 0.080–0.106 ms per C4 pass and
0.039–0.040 ms per C8 pass. Active copies sustained 57–58 GB/s
of payload. If each source read and destination write traversed
DRAM once at a combined 273 GB/s, active copy time would be
about 0.49, 0.87 and 0.36 ms per pass. That is a bandwidth
model. The batch kernel must move the same payload faster
to deliver the larger saving.

First test the existing vectorized EXL3 GPU copy with one launch
for all three aligned projections. Compare it with the three
copies using mapped scratch, exact projection sizes and a
working set larger than L2. A 70–100 µs result would save about
0.4–0.6 ms per C1 pass and 0.7–1.1 ms per C4 pass before any
change to the gate. Use the same resident policy, execution
flags and payloads in the serving comparison.

The Spark-1 fixture copied eight four-bit experts (70,778,880
bytes total) from mapped pinned scratch and verified every
destination byte. Median times were 149.87 / 82.40 / 149.50
µs per expert for the three-copy, vectorized, and closing
three-copy legs. Applying the measured ratio to the traced
active-copy intervals predicts about 0.52 / 0.91–0.93 / 0.39
ms less time before gate release per miss-bearing pass at
C1/C4/C8. This assumes the three-bit ranges benefit similarly
and the GPU copy retains its rate during serving. Across all
344 promotion sites per rank in the saved trace, the resident
gate covered every active copy and no other local GPU kernel
overlapped it. The gate launches a single one-thread block,
so its footprint is small. If the gated GPU copy loses its
fixture gain, measure its dispatch and active duration
separately from the interval between copy completion and
release. Early release places the transfers alongside a
different set of kernels.

The opening uninstrumented service boot counted 3,278 decode
promotions for 19,460 graph expert reads on each rank. Applying
the four-bit fixture saving to every counted promotion gives
about 0.22 s across that boot, including warmup. The 18 measured
cells spent 118.62 s in engine decode. That rough 0.19% scale
illustrates how a miss-selected trace can overstate the expected
whole-workload gain. The shutdown counter does not identify
which cells promoted weights. Compare paired pass times and
read volume, and record actual dispatch on both ranks.

The vectorized treatment on executable `aba8a721dc1a` stalled
during the first serving warmup before the next collective
kernel entered on either rank. Both GPUs logged Xid 43 roughly
60 seconds after the stall began, consistent with the resident
gate's 60-second device timeout. The completion poll surfaced
CUDA error 719. The run did not establish whether the copy
launched or whether the following release write executed.
Retain ordinary copies. A follow-up should reproduce the
paused graph, service-stream copy and ordered release in the
same process and time those three boundaries before serving.

First-use CUDA kernel loading is the leading hypothesis. The
earlier paged graph had the same dependency for its scale
packing kernels and fixed it by preloading them before replay.
The failing treatment can first launch the EXL3 vector copy
while the graph is already paused. The standalone gate fixture
compares ordinary copies, a cold vector launch and a vector
launch materialized before replay, with identical stream and
mailbox ordering. It also exercises the production mapping
using aligned direct reads into CUDA-registered host memory.
A host watchdog records enqueue and GPU progress before
releasing the test gate, so a stall can be diagnosed without
waiting for the device trap. On both Sparks, with CUDA lazy
loading confirmed, the cold vector launch stalled at host
enqueue while the gate remained closed. The watchdog opened
the test gate and host progress resumed. Ordinary copies and
the vector kernel warmed with a 16-byte startup copy both
passed 12 bitwise copies and ordered graph releases in each
of four cases per rank. Copying all three direct-read-backed
3-bit projections took 36.8–40.0 µs warmed versus 118.9–124.3 µs ordinary.
The corresponding 4-bit values were 55.4–57.7 versus
153.6–159.8 µs.

The serving retry stages the same 16-byte launch over zeroed
EXL3 scratch at startup, before any target graph can block.
Use ordinary, warmed vector and ordinary copies with lazy
loading forced, early release off, and both projection read
modes enabled. Verify the startup marker and actual vector
dispatch on each rank. The closed bracket used executable
`0f687edd5e61`. The treatment made 3,272 vector copies per
rank. All 78 outputs and prefix counts per arm matched,
both ranks stayed at zero swap, and operation streams
matched within each arm. Position-specific speculation and
step and row counts matched except for one extra judged
third-position proposal in one C8 prose repeat relative
to the closing control.

| Median engine decode, tok/s | Ordinary | Warmed vector | Ordinary repeat |
| --- | ---: | ---: | ---: |
| C1 code | 26.97 | 26.87 | 27.51 |
| C4 code | 92.55 | 92.72 | 92.66 |
| C8 code | 133.84 | 133.94 | 133.19 |
| C8 prose | 96.80 | 97.00 | 95.96 |

C1 code was slower by 0.47–0.67 ms/pass against the opening
control at equal reads and by 0.57–3.12 ms/pass against the
closing control. C4 code was mixed. All C8 code repeats
were 0.15–0.97 ms/pass faster against the opening control
and 1.06–3.12 ms/pass faster against the closing control.
The largest C8 code read difference was 0.051 GiB per rank.
A separate queued trace follows actual copy, release, and
TP fold on matched C1 384-token code runs and C4/C8 runs.
Use it to identify whether copy duration, downstream
contention, or other pass work explains the C1 result.

The staged width-selective policy preloads the same kernel
at startup, and uses it only from eight live requests.
This preserves ordinary copies during batch tails even
when a few requests carry many speculative rows. The
same-binary warm long comparison holds early release off.
It checks exact outputs and requires both ranks to report
all vector copies at eight or more live requests. No
throughput claim for the policy until that comparison.

Test early release independently with the ordinary three copies.
Publish the graph release on the service stream after all cold
outputs have been queued, then enqueue promotions. The next
layer can advance while the copies finish. Different layers
share the same cold staging slab, so guard the next host read
from overwriting a pending copy's source. Retire pending copies
before leaving the target pass so eager use and binding
publication remain ordered. A win requires the next layer's
compute to progress while the copy runs. Memory contention or
an early subsequent miss can absorb part of the predicted
overlap. Both candidates require matched serving measurements.

Replaying the recorded copy durations against the next
scratch use gives enough room at all 344 promotion sites
per rank in the traced C1, C4 and C8 code passes. Even
excluding collectives and prefetch, every site had at least
0.32 ms of subsequent GPU work before the next serviced
route packet or pass end. With copy durations and the
remaining graph held fixed, the local overlap budget is
1.22 ms per C1 pass, 2.11–2.18 ms per C4 pass, and
0.91–0.92 ms per C8 pass. These figures cannot be added
across ranks.

The first hypothetical copy window after release contains
122–135 µs of L2 prefetch per site at the rank medians.
Starting 256 µs later mostly shifts that overlap to dense
projections and attention, and would move a few copies
past the next scratch deadline. If early release saves gate
time without improving throughput, measure the next layer's
prefetch and first projection before changing the timing.
The replay does not model shared memory-bandwidth contention.

The early-release bracket on `4d99be08d22c` dispatched at
2,842 promotion-bearing layers on each rank in the middle
leg. Both ranks stayed at zero swap and agreed on the
operation streams. The 78 greedy outputs and total accepted
counts match both controls. C4 code changes the number of
engine passes by one in some pairs, so those timings also
reflect different batching.

| Workload | C1 engine tok/s | C4 engine tok/s | C8 engine tok/s |
| --- | ---: | ---: | ---: |
| Prose, off/on/off | 41.93 / 39.48 / 41.75 | 83.68 / 83.43 / 83.39 | 97.03 / 97.36 / 97.11 |
| Code, off/on/off | 26.81 / 26.74 / 27.15 | 90.29 / 91.30 / 90.96 | 133.35 / 133.48 / 131.85 |

C8 code shortened every paired pass by 0.12–2.40 ms
against either control, with the same decode steps and
process read differences within 0.074 GiB per rank. Median
C8 code cohort wall was 8.292 / 8.171 / 8.395 s. C1 prose
included a 2.9–3.1 ms slowdown in a zero-read repeat where
promotion release has no work to move. C1 and C4 did not
show consistent gains against both controls. Keep early
release opt-in. To evaluate a width-selective policy, first
time copy completion and the downstream prefetch on the same
misses, then check warm long-context C8 alongside C4.

Reprice the copy at the dependent fold using the slower of the
two observed arrivals. In 44 matched code passes, scaling
the active copy durations by the warmed direct-buffer fixture
ratios saves a modeled 0.76, 1.35 and 0.57 ms per pass at
C1/C4/C8. Moving all copy work past release gives ideal
limits of 1.23, 2.17 and 0.92 ms. The estimates from the
preceding rank-local interval and the current fold-duration
difference agree closely. This trace deliberately contains
misses and holds all other work fixed. The opposite C1
direction in the opening serving pair makes the copy-to-next-
consumer interval a test priority.

A queued device fixture starts the three-range copy and the
actual 16-block, 12 MiB prefetch from a shared graph
timestamp. It compares three ordinary copies with the
192-block serving kernel and smaller 48- and 96-block
vector launches, with exact byte checks and solo controls.
It measures when the prefetch, copy and both are ready.
The fixture isolates LPDDR and SM contention without TP
folds or disk reads. The queued serving bracket holds early
release on and compares ordinary, warmed vector and ordinary
copies on longer warm 32K panels at C1/C4/C8. It requires
the closed lazy-load control, preload and dispatch evidence
on both ranks.

The older 33,375-token prefill captures give less reason to
prioritize the same changes there. Pairing each router with its
accumulator accounts for 240 MoE sites and all 5,652 expert
`pread` calls on each rank in each capture. In the ordinary
captures, expert reads ran without traced GPU work for
0.13–0.31 s per rank across the whole 24–25 s request. The trim
treatment raised that interval to 0.43–0.73 s in its 41 s trace,
where Engram and peer waits also increased sharply. The 290
expert promotions took about 0.04 s of copies per rank in all
three traces. Overlapping reads can still compete for bandwidth,
and shorter waits on one rank can affect the next collective.
Keep decode as the first target for moving promotions and waking
expert readers sooner. For long prefill, prioritize the Engram
wait and MoE projection path. These captures predate coalesced
expert reads and the larger Engram row cache.

### Pack completed cold routes into short verification launches

The ready service currently masks the full sorted slot array for
each completion wave. On a 48-row verification, that means 336
slot positions and up to 20 long-run positions in the projection
grids, even if only one completed expert is selected. The earlier
singleton treatment only covered experts selected by one row.
This candidate handles repeated assignments and multi-expert
waves, using the existing short-run kernel for each complete run
of at most 16 rows. A wave with six routed assignments launches
over six slots. Waves above 64 assignments or with longer runs
take the mask path.

Pack logical slots from the host router packet, upload the packed
order and run lengths on the service stream, and scatter down
outputs to their original positions. A pinned arena holds
disjoint upload sources until the existing service event retires.
The resident graph and expert reads are unchanged. A 10–50 µs
saving per eligible cold launch would remove about 0.08–0.40 ms
from a C8 pass with eight miss-bearing layers and one eligible wave
per layer, before accounting for overlap. Small CPU packing and
unchanged SSD waits may absorb that saving.

The host packing fixture covers repeated assignments, multiple
experts, the 16-row boundary and capacity fallback. The queued
CUDA fixture compares the compact ready wave with masked and
unfiltered execution, including the separate one-slot case.
The same-binary off/on/off trial measures both read-bearing
and warm paths and verifies use on each rank.

The route capture on `794d952a1e4d` identified every cold
expert using the incumbent residency replay, matching the
recorded miss count at every event. Across 18,800 target
layer visits in the 12 decode phases, every one of the
6,119 cold expert runs per rank used at most 16 rows.
Singletons accounted for 67.5% of C8 prose cold runs and
84.4% of C8 code cold runs. There were 2,230 miss-bearing
layer visits above 16 target rows. On those visits, the
existing wide cold projection grids can return without
processing a live long run. The capture identifies which
work can be removed. It does not record the partition of
reads into completion waves, so the number of avoided
kernel launches and their time still need serving evidence.

Every miss-bearing visit in the capture also fit the compact
packer's 64-assignment limit even if all cold experts became
ready at once. The largest combined cold assignment counts
at C8 were 15 for prose and 11 for code. The widest single
cold run in any cell was eight rows. The median full-grid to
packed-position ratio at C8 was 84× for prose and 135× for
code under that all-ready assumption. This measures how
many positions the launch and mask stages have to visit.
It leaves the useful expert arithmetic and weight bytes
unchanged.

The host packer reproduced logical slot and run boundaries
on 768 recorded inputs. In a hot repeat on the development
CPU, C8 mean packing cost was 0.17 µs for prose and 0.22 µs
for code. This measures host packing only. The serving
comparison includes the metadata upload and projection
launches on the Sparks.

Counting both grid dimensions at nine gate/up and 40 down
blocks per position, the median C8 code geometry removes
141,000–220,000 projection CTAs per target pass. That range
groups all read completions together at each layer at one end
and schedules one expert per wave at the other. C8 prose removes
120,000–225,000 CTAs. The ranges include empty CTAs. Useful
projection tiles and expert payload stay fixed, so these counts
do not directly measure GPU time. The same calculation predicts
33–51 fewer kernel launches per median C8 code pass and 41–75
for prose, including the filter kernel.

The staged timing replay uses 12 recorded C1/C4/C8 route masks
and their actual layer bit widths, with one- and two-expert
completion waves for each workload. Time the complete mask or
packed enqueue chain through down in opening, compact, and
closing order. Every arm verifies bitwise logical scatter, and
the timed arms include host preparation and a pinned metadata
copy. Compare both repeated weights and a 64 MiB GPU cache
pressure sweep outside the timed interval. In the native replay,
compact won all four matched cases at each width on each Spark,
with and without the sweep. Median savings against the faster
control were 6.4–7.5 µs at C1, 22.9–25.6 µs at C4, and
46.2–53.1 µs at C8 through down. Median host enqueue savings
were 1.8–2.2, 1.8–2.2 and 5.4–5.9 µs, respectively. The
host and device intervals can overlap. The replay isolates the
launch cost from scheduling and SSD reads.

The private TP2 off/on/off bracket used binary `d8a200748ef7`
from `f5695755` plus the recorded build patch. The treatment
packed 26,695 and 26,568 completion waves on ranks zero and one.
Both ranks stayed at zero swap and agreed on operation streams
in every leg. All 78 short and 72 mixed completions, plus the
eight staggered completions, matched both controls. Short
and mixed probes had zero prefix hits.

| Median short engine decode, tok/s | Opening | Compact | Closing |
| --- | ---: | ---: | ---: |
| C1 prose | 41.84 | 41.72 | 41.63 |
| C1 code | 27.08 | 27.04 | 25.57 |
| C4 prose | 83.60 | 83.12 | 83.28 |
| C4 code | 91.91 | 93.49 | 92.75 |
| C8 prose | 96.61 | 96.16 | 95.47 |
| C8 code | 133.03 | 134.81 | 132.78 |

All three C8 code pairs beat both controls at identical pass
counts, decode rows and speculative attempt and acceptance
vectors. On the third repeat, target captures matched both
controls. It saved 0.58 and 1.42 ms per pass, while reading
42 MiB more per rank than the opening control and the same
bytes as the closing control. The first repeat's 11.62 ms
gain over the opening control falls to 3.12 ms against the
closing control. Treat that difference as control variation.
C4 code saved 1.12–2.99 ms per pass against the closing
control, with exact work and capture sequences. Prose results
were mixed.

Mixed-cohort wall medians were 18.08/18.06/18.06 s at C1,
10.73/10.67/10.73 s at C4, and 8.25/8.27/8.27 s at C8.
Staggered completion was 28.25/28.34/28.35 s, and the C4
tool fixture took 25.23/25.34/25.35 s. Retain compact
routes as an opt-in with a measured code benefit. The isolated
launch savings support testing again on longer decode with
the same graph capture sequences and read volume.

#### Measure the read handoff before moving cold input preparation

Cold input rotation reads resident EXL3 scaling vectors and the
hidden row, so it could run before the expert payload arrives.
The service wave currently uses compact scratch positions that
are assigned when reads complete. Preparing earlier would need
stable cold positions or an indexed gate/up input, plus a dependency
to keep writes out of the resident wave's scratch.

In the saved two-rank 32K and 64K decode profile with split projection
reads enabled, the first cold mask and input rotation took 10–14 µs
from filter start to the end of rotation at the median. Replaying
every cold wave's filter and input rotation at zero GPU cost, and
holding other work fixed, gives the following mean TP2 savings.
This uses the preceding fold as the local origin and the later
arrival at the next fold to determine the modeled change.

| Warm context | C1 | C4 | C8 |
| --- | ---: | ---: | ---: |
| 32K | 0.127 ms/pass | 0.395 ms/pass | 0.245 ms/pass |
| 64K | 0.076 ms/pass | 0.132 ms/pass | 0.144 ms/pass |

This isolates the GPU preparation time. The compact route path also
changes the projection launch shapes and metadata transfer. Those
changes need the serving bracket.

Across identifiable dispatches, packet end to the reader broadcast
was 9–12 µs at the median. At C1, broadcast to the first reader's
condition-wait return was 120–348 µs depending on rank and context.
From resident gate start to first cold GPU work, the C1 medians were
1.42–1.48 ms, versus 11–13 µs at C8. A first syscall can complete
before the entire expert is executable. Among C1 layers with exactly
three syscalls and a last return after the gate, the last return
trailed the later of the second return and gate start by a median
140–227 µs. The syscall export has no projection IDs. The caller
return PCs distinguish the split and coalesced branches of the
recorded binary. Mapping both branches against the disassembly
identified 176/126 single-split layers per rank at C1 for 32K/64K,
136/110 at C4 and 135/100 at C8. The paired per-layer syscall
patterns agree between ranks. At C8, only 3–8 cases per rank
and context left a post-gate gap between the last two completions.

For these single-expert layers, assume down always returns last.
Cap the available I/O tail by the time from the service filter
through gate/up to the start of down rotation. The paired
arrival model then gives an optimistic 32K/64K saving of
0.53/0.34 ms per C1 pass, 0.40/0.34 ms per C4 pass and
0.05/0.03 ms per C8 pass. The model gives the early launch no
additional handoff cost. Layers with two split experts are
excluded because the traces do not identify which projection
belongs to which expert. This makes early gate/up a C1/C4
candidate if the typed readiness probe confirms a lead.

The existing isolated native AIO comparison used coalesced workers
as its control. For one or two misses the current decode path uses
parallel projection reads. A second probe holds the exact gate, up,
and down offsets fixed and compares the worker path with separate
native AIO requests in opening/candidate/closing order. Check the
first and last whole experts as well as the time between gate/up
readiness and whole-expert readiness. Earlier gate/up availability
only helps if it survives the resident gate and covers meaningful
GPU work before down is ready.

On the local SSD probe, split native AIO completed a single expert
0.39–0.44 ms sooner than the faster control median across the two
Sparks. For two experts it improved first completion by 0.45–0.73 ms
and last completion by 0.44–0.49 ms, measured against the faster
control medians. The first and last completions beat both paired
controls in all 24 samples at each depth on each host. Median
gate/up readiness led whole-expert readiness by 0.36–0.41 ms on
native AIO. Submitting the requests inline took 26–52 µs.

The staged decode reader submits the same three projection ranges
for each one- or two-miss wave. It publishes an expert after all
three reads finish, so the first serving comparison can isolate the
I/O backend. A partial submission drains before the worker path
reuses the destinations. Host tests covered bytes, completion
order, short reads, thrown callbacks and context reuse. The
CUDA-registered test checks the same bytes after GPU consumption.
Earlier gate/up launch is a follow-up once the whole-expert handoff
has been measured under serving load.

Replay the whole-expert readiness deltas on matched 32K and 64K
target passes. The paired SSD deltas against the faster control
are 395–401 µs for one expert and 457–458 µs for two. Apply each
delta only to read time remaining after the resident gate starts,
hold the consumer work fixed, and take the slower rank at each
subsequent fold. Include two-expert layers in the primary estimate
when the rank issued one consumer wave. That gives 2.50–3.89 ms
per pass at C1, 1.85–1.91 ms at C4, and 0.15–0.28 ms at C8.
Including both waves at two-expert sites gives a sensitivity range
of 3.10–5.09, 3.01–5.58, and 0.57–1.69 ms, respectively. The
trace lacks per-expert IDs for the two-wave case. The model holds
GPU wave boundaries and submission conditions fixed. Earlier I/O
may change those boundaries, and the SSD fixture ran in isolation.

The serving trial keeps the worker or native path's three-read
geometry and uses one binary with off/on/off order. It uses two
diverse short-prompt panels at C1/C4/C8 with 128, 384 and 768
output-token caps. Compare engine pass time on exact outputs
and equal per-position speculation, and record prefill, per-rank
read bytes and cohort completion separately. Confirm native
dispatch in the treatment after the mapped-byte fixture passes
on both ranks.

### Skip empty 16-row subtiles in long decode expert runs

The two-rank decode trace separated the 16-row and 64-row gate/up
and down kernels by their actual graph nodes. The 64-row kernels
accounted for 6.46–6.47 ms of summed GPU kernel time per C4 target
pass at 24 rows and 9.98–10.03 ms per C8 pass at 48 rows.
The 16-row kernels accounted for 63.9 ms and 86.8–87.3 ms,
respectively. C1 at four rows issued only the 16-row kernels.
These are rank-local kernel durations. They include CTAs that
return without doing a projection.

Across all 78 passes of that capture, the timing buckets give
347,040 routed assignments over 3,120 target layers. Both ranks
logged 116,011 distinct expert selections summed over layers,
so 66.6% of assignments reused an expert already selected in
the layer. The resident grid had 425,400 expert positions across
both tile classes. Subtracting 597 cold selections and including
3,120 shared runs gives 118,534 live positions, or 27.9%.
This counts grid positions before weighting their output-column
blocks. The denominator excludes separately launched cold grids.
Across resident and cold work together, packed row slots fill at
most 20.5% of the untrimmed projection tile rows. This upper
bound charges each routed run the minimum 16 rows and accounts
for the shared run's actual 16- or 64-row tile. These two ratios
describe launch and tile geometry. They do not estimate the
fraction of time spent doing arithmetic or reading weights.

The queued EXL3 route trace can measure this geometry directly
by verification width. Count distinct routed runs, the shared
run, the bounded kernel grid positions, and occupied 16-row
subtiles of each 64-row group. This separates physically issued
target rows from live requests and judged draft attempts. Peak
and p95 short-run counts can inform a compact grid design.
The active counts before resident/cold masking are upper bounds
for one resident launch. The trace's logical trellis bytes are
payload visits before cache effects, rather than measured DRAM
traffic. Use separate kernel timings to decide whether shrinking
the grid, trimming row work, or changing weight staging warrants
a serving trial.

Joining the exact target routes to the resident and cold masks
recovered 5,920 C1, 6,240 C4 and 6,640 C8 layer visits from the
two-rank trace. The 16-row resident kernels had an active run
leader at 59.3%, 41.5% and 32.8% of their grid positions,
respectively. Each leader fans out over nine gate/up and
40 down blocks at this TP geometry.

For verification widths of 17–48 rows, a compact list with a
grid of four positions per row rounded up to eight would have
fit every recorded C8 layer. Counting narrower paths at their
original dimensions, it would issue 60.1% of the existing C8
short grid. Six C4 sites would still overflow. A 4.5-position
bound fit every captured route at both concurrencies and
issued 68.1% of C8 and 90.0% of C4 positions. New routes can
exceed these observed bounds. A serving implementation needs
an overflow path and must account for list construction.

First measure the hardware cost of empty blocks. The isolated
recorded-route replay keeps the original order, mask, arithmetic,
tiles and intermediate storage. It changes only the short
gate/up and down nodes in the captured graph. Trim just the
trailing empty positions, then add extra no-work blocks past the
slot bound, then restore the original grid. The four C8 route
cases trim 1,470–1,764 combined CTAs, equivalent to roughly
59,000–71,000 CTAs across 40 layers if the same geometry held.
Compare the time through down and require bitwise output parity
across all four arms. Padded blocks can exit before a metadata
load, so their measured cost does not directly establish the
cost of holes inside the normal grid. The replay leaves the
resident graph and paging path unchanged.

Both Sparks completed all 12 route cases with bitwise output
parity in all four arms. At C8, appending one full grid's worth of no-work
positions cost 12.9–18.1 µs per
layer against the midpoint of the two full-grid controls.
Trimming the actual tails won five of eight C8 comparisons
against the faster control and lost three. Median savings
were 2.15 µs on Spark-1 and -7.04 µs on Spark-2. Across C1
and C4 it won five of sixteen such comparisons. These data
show a cost for padding substantially beyond the current
grid. They leave the benefit of trimming its small trailing
region unresolved, before charging any compaction work.

The shared expert supplies one full-batch run. At 24 rows its
64-row tile can skip two of four 16-row subtiles, and at 48 rows
it can skip one. Routed runs above 16 rows can also have empty
subtiles. `DGPP_EXL3_DECODE_TRIM_ROW_TILES=1` reuses the prefill
trim mechanism in those long-run kernels. It skips activation
staging and tensor-core instructions for complete empty subtiles.
The draft's long expert runs use the same kernels and also select
the trim when enabled. The timings above isolate target graphs.
Weight reads, layout, launches, the deep shared-memory ring and
the live rows' accumulation order stay the same. A 10–20% reduction
in the affected kernel durations would remove roughly 0.6–1.3 ms
of their C4 time and 1–2 ms at C8 before accounting for overlap.
The gain may be smaller if weight reads or empty-CTA scheduling
dominate, or if the extra bounds checks cost more than the saved
instructions. Run the masked graph-wave parity fixture and compare
same-binary serving with the flag off, on and off again.

The matched comparison on `8776136aba26` passed the masked-wave
fixture in both modes. All 78 greedy completions matched both
controls, rank operation streams matched, and swap stayed zero.
For off, on, off, C8 prose engine decode was
97.20 / 97.69 / 96.13 tok/s. Every paired prose C8 pass comparison
favored trim. Mean pass time in each repeat fell by 0.65–1.81 ms
against the opening control with identical observed storage reads,
and by 0.54–2.34 ms against the closing control. Acceptance and
pass counts matched in all three C8 prose repeats.

C4 prose had nearly identical candidate and closing-control medians
at 83.82 and 83.81 tok/s. C8 code medians were
133.51 / 133.62 / 133.74 tok/s, with individual comparisons moving
in both directions. All tool cases passed, taking
25.75 / 25.64 / 25.68 s. Keep trim opt-in while weighing the repeatable
small C8 prose gain against the results at other widths and workloads.

The same traces give a separate cost for building the slot order
before those projections. Its quadratic stable sort and group
construction took a median 0.085–0.088 ms per 40-layer target pass
at four rows, 0.156–0.157 ms at 24 rows, and 0.292–0.294 ms at 48
rows. These are summed kernel durations per rank in 16, seven and
seven walks, respectively. At 48 rows, the demand packet and
resident mask kernels add a combined 0.110–0.116 ms. Optimizing
the sorter alone therefore has a ceiling of about 0.3 ms per pass
in that trace. Compacting its output could also reduce the grid of
short-run projection CTAs, whose cost is separate from this budget.

The first change to the routing producer groups the stable slot
sort and the resident mask into a single GPU launch. The packed
key preserves each expert's slot order. A block scan builds the
same long-run table while the order entries receive their existing
resident-mask encoding. The cold service stream can reuse those
entries when it selects a new ready wave. The comparison covers
112–512 slots and uses the existing path below and above that range.
At 48 rows the original sort and mask total about 8.5 µs per layer.
A combined kernel that takes 4.5–6.5 µs would save 0.08–0.16 ms per
40-layer pass before overlap. Measure the native result and require
the same ordering, padding and cold remasking before testing serving.
This experiment measures preparation. A compact projection grid
requires separate accounting for the cost to build and consume it.

The resident-order off/on/off bracket used executable
`2e3240ab813dd`. Both ranks dispatched the fused path in the
middle leg. All 78 outputs, step counts and total speculative
work matched each control. Each leg closed with zero rank swap,
matching operation streams and a successful tool cohort.

| Workload | C1 engine tok/s | C4 engine tok/s | C8 engine tok/s |
| --- | ---: | ---: | ---: |
| Prose | 41.74 / 41.83 / 41.75 | 83.86 / 83.43 / 83.13 | 97.28 / 97.29 / 96.65 |
| Code | 26.95 / 27.33 / 27.11 | 90.58 / 92.66 / 93.33 | 134.13 / 133.91 / 134.17 |

C1 runs below the 16-row dispatch threshold. Its code repeats
still moved by up to 1.87 ms/pass at identical process read
volume and speculative work. The C4 code closing control
outscored the candidate. C8 prose changed by 0.01 tok/s against
the opening control and 0.64 tok/s against the closing control.
The C8 code read differences were at most 0.064 GiB per rank
per cell against either control. The tool cohort took
25.71 / 25.79 / 25.73 s. These tests establish output parity
and leave the predicted sub-millisecond saving unresolved.
Keep the path opt-in. Resolving it would require tracking the
fused kernel through the first projection on the same routes
at a width that actually dispatches it.

### Use 32-row expert tiles for intermediate verification widths

In the saved two-rank prose trace, the long-run gate/up and
down kernels summed to 6.40–6.46 ms per 24-row target pass
across seven passes. They used 64-row variants, including
124 registers per thread for gate/up and 74 for down, with
87–92 KiB of dynamic shared memory. The launch can have an
active shared expert even when no routed expert reaches 17
rows. Many blocks in the long-run launch may return early.

Use the routing capture to count that work directly. Pair each
C1, C4 and C8 measurement with rank-local monotonic timestamps
and reconcile its layer records with the scheduler's decode
step count. For each exact set of routes, distinguish shared
and routed long groups, masked request rows, issued group
positions, active group positions, and used rows within a
tile. Compare 16/32/64-row grouping under the same routes and
report any additional expert weight groups from splitting.
The route capture records cache misses as counts. Occupancy
from all routes gives an upper bound on any individual
resident or ready wave.

Both ranks recorded identical geometry in the 12 phased
decode probes. In the 17–32-row bucket, C8 prose had 3,360
target layer visits and C8 code had 720. Only 14.1% and
15.0% of their issued long-run positions could be active
even before filtering for residency. Their untrimmed
64-row tiles used 37.1% and 39.6% of rows. Skipping empty
16-row subtiles raises these fractions to 74.1% and 79.2%.
The 32-row grouping model gives the same fractions and
no extra weight groups in this bucket. Its opportunity
is a smaller kernel resource footprint with the same
arithmetic and read reuse.

For 17–32 target rows and top-6 routing, use the existing
tensor-core implementation with two 16-row fragments instead
of four. Both slot-order producers emit slices of at most 32
rows for this path. This also handles a long run caused by
repeated expert assignments. At no more than 224 slots, the
original long-run list capacity still covers every possible
partition of the slots. The launch count, 128-column weight
tile, reduction order, and original logical destinations are
preserved. A 32-row run normally reads each expert's weights
once. A longer run in this mode is split and can reread them.

Compare against the 64-row tile with empty-subtile trimming
enabled in both arms. A 10–20% gain in the long-run kernels
would remove about 0.6–1.3 ms from a 24-row target pass before
overlap. Since trimming already skips the unused tensor-core
work, the remaining opportunities are resource footprint and
the memory pipeline. The native checks cover 16/17/24/32/33
rows, repeated routes, both order producers, and the fused
down-rotation epilogue.

The short-prompt off/on/off bracket used binary `10265e269dda`.
Both ranks verified the dispatch setting, zero swap and matching
operation streams. All 78 outputs per arm and speculative totals
matched. One C4 code repeat ran 40 engine passes in the opening
control and 39 in both subsequent arms, so the strict work-parity
gate rejected that cell. The scheduler log shows the opening
control prefilling three requests first, then starting the
fourth 456 ms later, after a three-request decode pass.
The treatment and closing control both prefilled all four
in one group. All three arms still processed 155 decode rows.

| Workload | C1 engine tok/s | C4 engine tok/s | C8 engine tok/s |
| --- | ---: | ---: | ---: |
| Prose, off/on/off | 41.27 / 41.81 / 41.83 | 83.53 / 83.46 / 82.50 | 96.79 / 97.25 / 97.18 |
| Code, off/on/off | 27.02 / 27.05 / 26.90 | 92.73 / 92.74 / 92.17 | 132.78 / 132.53 / 132.95 |

Each paired C8 code repeat was slower with the narrower tile
against both controls, by 0.37–9.31 ms per pass. Process read
differences were at most 0.062 GiB per rank per paired repeat.
C8 code admitted all eight together in every arm only in
the second repeat. In that repeat the treatment added
0.37 ms per pass against opening and 0.63 ms against closing.
Both other treatment repeats started two requests in a
later prefill group, so their larger pass differences
also reflect changed routing and batch history.
C8 prose improved by 0.11–1.07 ms per pass against the closing
control but one repeat lost against the opening control. Median
service time stayed near 8.2 s for C8 code and 10.9 s for C8
prose. Keep the path opt-in. The pass timings include the
consumer and leave the slowdown unlocalized between the
projections, rotations and other graph work.

Eligibility depends on the verification shape. In the two
recorded short repeats per cell, this dispatch covers 0/92,
2/96 and 84/106 prose passes at C1/C4/C8, and 0/56, 24/60 and
18/60 code passes. In the steady warm 32K and 64K windows,
C8 spends about 71% and 90% of the target graph envelope
at eligible widths, against about 10% and 21% at C4.
These are coverage measurements from earlier graphs.

The compiled trimmed 3/6- and 4/6-bit variants use 126
registers per thread in both 64-row projections. At 32 rows
they use 74–76 in gate/up and 74 in down. These variants
have zero stack and local-memory allocation. The shared-memory
limit remains one CTA per SM. Across routed and shared cores,
dynamic launch allocation is 92 → 87 KiB for 3/6-bit and
87 → 99 KiB for 4/6-bit, plus 1 KiB static. The implementation
uses less memory per window and queues more windows. Routed
three-bit stages increase from four to six, routed four-bit
from three to six, and shared six-bit from three to four.
If the bracket is mixed, hold ring depth fixed in a matched
tile replay to isolate row geometry from pipeline depth.
In the gate/up replay, cap the 32-row ring at four, three
and three stages for 3-, 4- and 6-bit weights respectively.
The capped launch uses 61.5 KiB of dynamic shared memory
for both routed precisions, keeping the shared-memory
limit at one CTA per SM. Compare 64 rows, 32 rows with a
deep ring, and 32 rows with a capped ring. Use identical
recorded routes and resident masks and time through the
input rotation for the down projection. This measures
whether the gate/up pipeline contributes to the serving
regression. The down projection and full graph need
separate attribution.

The cap replay matched rotation output bytes for all eight
routes on both Sparks across all four arms. With sequential
gate/up launches, the capped ring was 1.4–15.6 µs slower than
the faster deep-ring control on every Spark-1 route. Spark-2
was mixed, from 11.4 µs faster to 5.8 µs slower. This gives
little support for the cap as a fix for the full-graph result.
The next fixture holds rotated input fixed and times the
32- and 64-row down projections alone and through slot
accumulation. It checks both raw contribution bytes and the
combined BF16 output on the same eight route packets.

The exact resident masks show where the long launch can use
more parallelism. At eligible short C8 prose widths, the
shared expert is the only long run on 55.3% of layers.
The median layer has 9 active gate/up CTAs out of 99 issued
and 40 active down CTAs out of 440 issued. At C8 code,
47.5% are shared-only and the corresponding medians are
18/117 and 80/520. At C4 code, 93.3% are shared-only.
Counting active CTAs bounds how many SMs can have real
work. It gives no duration for the blocks that exit early.

In the warm 32K/64K C8 capture, pair the short and long
projection launches at all 40 sites of each eligible graph.
Median observed overlap rounds to zero per pass on both
ranks. The long launches occupy 4.80–4.86 ms in gate/up
and 1.32–1.36 ms in down per eligible pass. These intervals
bound the gain from overlapping the disjoint short and long
outputs if both retain their individual speed. To test this,
join both gate/up launches before down-input rotation and
join both down launches before accumulation. Start with
gate/up, which has the lower active CTA count. Time both
producers through their first common consumer because they
share memory bandwidth and may slow each other down.

The gate/up overlap fixture keeps the exact layout and
mask of eight recorded C4/C8 route packets, covering
19/24/27/32 rows, one to three long groups, and both routed
bit widths. It uses generated trellis payloads with the
serving dimensions. Both graph arms use the same rotation
and gate/up kernels. The treatment forks after input
rotation, runs long gate/up on a second stream, and joins
before down-input rotation. Compare that consumer's full
destination bytes, including masked rows, and bracket its
completion time with serial controls at both tile sizes.
The native replay on both Sparks matched the consumer's
output bit for bit in all 32 comparisons, with eight routes,
two ranks and both the 32- and 64-row long kernels. It
beat the faster serial control by 34–108 µs per measured
layer case. Median savings were 70–72 µs in the four
rank/tile-size combinations. Across 40 eligible target
layers, that median would save about 2.8 ms per pass if the
same overlap carried over. The standalone replay uses
synthetic weights with recorded routes and excludes SSD and
TP traffic. An opt-in integration forks only the resident
paged graph and rejoins before down-input rotation. Verify the
consumer and TP fold timing in a matched serving comparison.

### Rotate the decode expert's down input in the gate/up epilogue

The decode gate/up CTA writes 128 BF16 SwiGLU values per row.
The next kernel reads exactly those 128 values, applies the down
matrix's input scale and rotation, and writes FP16 for the down
GEMM. Move the existing rotation into the gate/up epilogue while
the values are still in registers. Keep the gate, up, SiLU and
SwiGLU BF16 roundings and the same FP16 rotation store. This
removes a kernel and the intermediate write and read. Keep both
expert tile sizes, the existing trellis staging and logical
output scatter. The compact grouped prefill has its own path.

In the archived two-rank short-prompt trace, target graph
down-input rotation alone took 0.16–0.18 ms per four-row
pass, 0.31 ms at 24 rows and 0.39–0.40 ms at 48 rows. This is
the summed duration of the smaller rotation grids over 40
layers per pass. Saving that launch time depends on the gate/up
epilogue keeping the same occupancy. Each warp in the fused epilogue
rotates both gate and up for its row before producing the down
input, so register pressure and serial lane work can offset
the removed kernel. Measure an off/on/off serving bracket
after bitwise checks on long and short runs, masked ready
waves, and sliced experts.

In the later 32K/64K two-rank profile, the launch grid identifies
all 40 down rotations in each paired target graph. The in-graph
rotation costs average 0.18 ms per pass at C1, 0.33 ms at C4
and 0.43–0.44 ms at C8, with similar means at both contexts.
This excludes cold-service rotation and measures the launch
time at stake before any increase in gate/up duration.

Compiled SM121 resources from trial executable `d9192b4e603b`
show 64 registers per thread in both modes for the short
3/6-, 4/6- and 6/6-bit gate/up kernels. In the corresponding
long variants the counts move 124→125, 124→125 and 125→127.
Stack and local-memory allocations are zero in both modes.
The launcher requests the same dynamic shared memory in
both variants. These shapes already allow just one gate/up
CTA per SM by shared-memory capacity, so the register increases
do not change that residency limit. A serving difference can
still come from the fused instruction path, memory traffic
or interference. Time from gate/up launch through down input
readiness on matched routes if the full bracket calls for it.

The SM121a instruction listing of those six variant pairs
has the same static tensor-core instruction count before
and after fusion. The fused gate/up bodies gain 435–444
non-NOP instructions, including 80 extra shuffles, and
remove one block barrier. Those counts describe generated
code. The separate down-rotation kernel also executed
shuffle instructions, and branches and loops determine
which of the static instructions run. The baseline has a
warp per row and projection for gate/up output rotations.
The fused epilogue uses one warp per row for both output
rotations, SwiGLU, and down-input rotation. In a four-row
run this reduces the number of warps doing output rotation
from eight to four and serializes the two rotations within
each warp. This explains how the epilogue can trade away
parallelism even with unchanged CTA residency.

The staged parallel epilogue uses the original warp-per-row
and projection output rotations. After their block barrier,
each row warp reads the rotated outputs from shared memory,
applies the same BF16 SwiGLU roundings and writes the FP16
down input directly. This restores the original gate/up
rotation parallelism while still removing the intermediate
global write and read. The barrier and shared-memory traffic
may offset the gain. Compare the total interval from gate/up
launch to down input ready across separate, fused, and
parallel fused modes at run lengths 1–4 and at wider runs.
At C1, the separate kernel sum puts about 0.18 ms per target
pass at stake before charging the fused epilogue. The staged
parity fixture covers masked and resident graph waves before
any serving comparison.

The recorded-route replay fixtures use the same resident masks
and routes on both ranks. They cover prose and code at C1, C4
and C8, with one 3-bit and one 4-bit routed layer for each
workload and concurrency. Select packets near the observed
median resident expert count and routed run length among
passes with all requests live. The four-row C1 fixtures use
16 resident routed experts. At C8 the 30-row code fixtures
use 64–65, while the 31-row prose fixtures use 44–49.
Use these packets to compare the producer and first consumer
with equal expert work in all three modes. The warm trace
and route fixtures came from separate diagnostic runs.

The replay uses synthetic weights in the serving TP2
dimensions with the saved expert IDs and masks. It prepares
gate/up inputs and slot order once, then compares bitwise
down-input buffers and times graph replays in separate,
fused, parallel fused, separate order. Both Sparks run the
fixture separately with serving stopped. The resulting
kernel timings isolate the input-ready handoff and need
serving measurements to establish a throughput gain.

Both Sparks passed the resident and ready-wave fixtures and
all 12 replay cells with bitwise output parity. The parallel
epilogue lost to the faster separate-rotation control in six
of eight comparisons at C1 and again at C4. At C8 it won six
of eight. Both 4-bit routes won on both Sparks, by 4.1–29.6 µs
per measured layer up to down-input readiness. The two 3-bit
routes changed direction across devices. The separate controls
also drifted by up to 35.3 µs at C8.

The demonstrated widths alone offer little coverage. In the
route trace, the 30-row code case accounts for four of 30 C8
passes in each repeat, and the 31-row prose case accounts for
one of 53. Those counts include retirement passes. Applying the
smaller device's measured 4-bit saving across the 20 4-bit
layers on only those passes yields about 0.011 ms/pass for code
and 0.002 ms/pass for prose in this trace. Keep a targeted
serving trial behind evidence that the gain survives at adjacent
widths and through the down projection itself.

The expanded replay selects 42 exact route packets. It covers
prose at 24, 28 and 31 rows, code at 30, 34, 40 and 46 rows,
both bit widths, and three resident expert populations per shape.
It brackets timing in both orders with the separate and parallel
epilogues, then repeats through the actual down projection.
The fixture compares every down-input and FP32 down-output byte.
It cross-compiled and awaits both-Spark execution.

The first fused epilogue completed its same-binary serving
bracket on `d9192b4e603b`, based on `f5695755`. Both ranks
matched operation streams within every leg and stayed at zero
swap. Greedy outputs match across all 78 short decode requests,
72 mixed requests and eight staggered requests. All tool
checks passed. In the 18 short cells the prompts had zero
prefix hits and the decode steps, draft rounds and accepted
predictions matched.

| Short decode workload, engine tok/s | Opening control | Fused | Closing control |
| --- | ---: | ---: | ---: |
| Prose C1 | 41.82 | 39.65 | 41.73 |
| Prose C4 | 81.80 | 83.55 | 83.44 |
| Prose C8 | 97.07 | 96.71 | 96.59 |
| Code C1 | 27.03 | 27.12 | 27.10 |
| Code C4 | 91.60 | 93.34 | 88.62 |
| Code C8 | 131.23 | 133.68 | 133.51 |

C8 code saved 0.67–3.63 ms per pass in all three comparisons
against the opening control. Against the closing control, it
saved 1.43 and 0.25 ms in two repeats and cost 0.59 ms in the
third. Per-rank read differences were at most 0.045 GiB for
these comparisons. The C1 prose effect changed direction
across repeats with equal read bytes. The C4 code controls
also varied substantially despite matching work and bytes.

| Service workload, seconds | Opening control | Fused | Closing control |
| --- | ---: | ---: | ---: |
| Fixed mixed C1 | 18.11 | 18.02 | 18.13 |
| Fixed mixed C4 | 10.76 | 10.74 | 10.80 |
| Fixed mixed C8 | 8.28 | 8.27 | 8.30 |
| Staggered | 28.67 | 28.97 | 28.71 |
| Tool C4 | 25.25 | 25.38 | 25.37 |

The fused setting remains opt-in. Mixed cohorts finish
10–110 ms earlier against both controls, and the staggered
cohort takes 260–300 ms longer. These differences have limited
repeats and include prefill and queueing. Use the saved-route
replay to distinguish an epilogue effect from ordinary timing
variation at the matched decode widths.

### Verify the selected EXL3 settings together

Use the same executable for both control runs and the candidate. Keep
minimum adaptive draft depth at two throughout. Enable the larger
Engram row cache, lossless three-bit scale packing, `wo_a` row tiling,
decode empty-subtile trimming, and confidence-first Markov scoring
in the candidate. Keep QKV pairing and fused resident ordering off.

The earlier Engram-cache and `wo_a` bracket saved 4.7–5.7% at
33K cold prefill. Use that as the prediction for the combined
prefill result. Confidence-first scoring and trimming cut work
on different stages of decode, but their individual serving
results varied by workload. Measure their combined effect at
C1, C4, and C8 with short prompts and warm 32K and 64K contexts.
The three legs used executable `2e3240ab813d` from source base
`f5695755` plus the recorded working-tree patch. Both ranks stayed
at zero swap and agreed on the operation stream in each leg.
All six cold probes kept identical outputs and zero prefix hits.
33K median engine prefill was 17.744 / 16.822 / 17.651 s in
opening / candidate / closing order. Every paired candidate
trial was 3.13–5.48% faster than both controls. The 8K
medians were 5.146 / 5.040 / 5.180 s, with a slower initial
candidate sample against both controls.

Warm outputs and cache hits matched. Eight of 24 warm cells
changed decode work against the opening control and nine
against the closing control. Most differences involved one
engine pass. First-token release membership also differed
in those opening pairs. At C8 64K, only one prose pair
matched work against both controls. The candidate saved
1.19 and 0.16 ms per pass against its two controls, with
different rank read bytes. No C8 64K code pair matched work
across all three arms. In short C8 prose, the candidate cut
pass time in all same-work pairs against both controls.
Short C1 code was slower in all three pairs against the closing
control despite identical work and read bytes in those pairs.

Mixed cohorts had matching outputs and similar completion
times at C1, C4 and C8. The one staggered cohort per leg
completed in 29.45 / 28.40 / 29.16 s, with engine prefill
19.08 / 18.06 / 18.85 s. The tool fixture passed in all
three legs. These results support the 33K prefill gain.
The decode settings need independent qualification under
controlled admission and comparable expert reads.

### Skip serving-only prefill route output

The direct EXL3 path copies route IDs to the host to start
expert reads after routing. Before that copy, the same stream
copies IDs and weights for the returned diagnostic vectors.
The serving adapters consume logits and generation state
independently of these vectors.

Across all 40 layers on each rank in read-free short C1, C4,
and C8 prefill, the two diagnostic copies account for a
median 3.3–3.6 µs of serialized stream time per layer and
5.0–6.0 µs of host CUDA API time. These clocks overlap.
The initial prediction is about 0.13–0.15 ms of route-handoff
savings for a 40-layer walk, with possible amplification when
the earlier required copy advances a cold expert's read.
The following synchronization still takes a median 6.7–6.9 µs
from the required copy's completion to host return. Segmentation
start to first expert rotation is another 29.7–33.9 µs per layer
at the median. During that handoff the host builds and uploads
a 166,320-byte expert view table per layer. The sync return
to table-copy submission takes 25.7–27.2 µs, including route
accounting, segmentation submission and view construction.
The table transfer itself takes 4.4–4.7 µs. The existing
decode graph table is a candidate for reuse when its published
layer and residency revision are current.

`DGPP_EXL3_SKIP_PREFILL_ROUTE_OUTPUT=1` omits the route vectors
and their pinned staging allocation in EXL3 serving. It
leaves the fold-overlap decision and the required expert-demand
copy in place. The memory plan saves 1,920 bytes per configured
prefill row per rank, or 7.5 MiB for 4,096 rows. Diagnostic
model callers retain route vectors by default. The short C1,
C4, and C8 serving bracket compares the same prompt groups
and reports read-free pairs separately. Native and serving
validation are pending.

### Share the EXL3 expert view table across prefill and decode

Direct prefill and the paged decode graph use the same logical
expert views, including the shared expert's three projections.
Prefill currently rebuilds its own table in pinned memory and
uploads it between routing and the first expert rotation. Reuse
the decode graph's existing per-layer allocation. Publish the
views on first use and when a promotion changes the residency
revision. Match the layer's weight and residency objects as well
as the revision before reusing the table. The decode path still
publishes its residency mask independently.

The direct-prefill route synchronization retires the prior
consumers and the pinned upload before a table can be rewritten.
All resident and ready waves use that same binding until the
layer's promotions run. Cold expert reads start at their usual
point. Eager paths without an assigned graph slot keep their
existing upload.

On the measured shape an unchanged layer skips 162.4 KiB of
metadata transfer and the corresponding host table construction.
The transfer alone accounts for about 0.18 ms per 40 unchanged
layers. The exposed saving depends on how much work the
segmentation kernels already hide and how often residency changes.
`DGPP_EXL3_PREFILL_REUSE_VIEWS=1` opts in. Gate the comparison
on exact outputs across promotions and eviction, then compare
short C1, C4 and C8 groups separately from 8K and 33K prompt
prefill. Native and serving results are pending.

### Spend part of the Engram memory saving on resident experts

With packed-three-bit resident scales and the larger Engram row
cache, the plan on both ranks goes from 4.58 to 2.91 GiB pinned.
Device allocation in the plan stays at 106.73 GiB. Opening and
treatment counters put Engram direct reads near 16.64 and
8.78 GiB per rank for the full campaign. Expert staging moves
from 327.46 to 328.38 GiB in prefill and 490.54 to 490.51 GiB
in decode. Those campaign totals include changes in scheduling
and decode-pass count.

The TP2 loader already keeps the scale vectors for mapped
experts. Promoting another expert into the startup resident
mask allocates its three trellises. This costs about 6.33 MiB
for a three-bit expert or 8.44 MiB for a four-bit expert per
rank, with the same resident scale storage. An extra 1.5 GiB
permits roughly 200 experts across the 40 layers while
slightly reducing the peak staging arena.

Replay the same recording with two startup masks that add
exactly 1,610,219,520 trellis bytes per rank and preserve the
incumbent residents. One distributes slots as evenly as the
recorded capacity curves permit. The other fits a weighted
objective on the first decode repeat and C1/C4 prefill.
Both pick expert IDs using only the first decode repeat.

| Replay result | Even growth | Tuned growth |
| --- | ---: | ---: |
| Experts added per rank | 204 | 200 |
| Held-out decode expert payload saved | 26.94% | 23.72% |
| Held-out decode miss-bearing layer visits avoided | 274 | 212 |
| Held-out C8 prefill expert payload saved | 14.88% | 21.89% |
| Held-out C8 prefill miss-bearing layer visits avoided | 5 | 12 |

The replay measures payload and read-bearing visits. The C8 prefill trace shares
prompt material with the training widths. In serving,
use the same executable, cached image bytes, read mode,
and speculation for the opening control, both growth
masks and closing control. Check actual memory and read
volume by rank on C1/C4/C8 workloads. The experimental
metadata aliases reference the original local shards and
preserve the original placement files.

The private serving bracket ran the opening control, even growth, tuned
growth, and closing control on binary `4d99be08d22c` (source base
`f56957550a87` with the recorded working-tree patch). All 78 short
decode outputs and 24 cold-prefill outputs matched per arm. Decode
steps and per-position speculative work matched across all 18 cells.
Both 64 KiB ranks had identical operation streams and zero swap.

| Width | Even / tuned code decode gain over the bracket | Cold prefill seconds, opening / even / tuned / closing |
| --- | ---: | ---: |
| C1 | 15.62% / 11.25% | 26.699 / 25.657 / 25.347 / 26.607 |
| C4 | 6.52% / 4.38% | 19.850 / 19.332 / 19.203 / 19.781 |
| C8 | 2.24% / 2.62% | 18.932 / 18.545 / 18.431 / 18.860 |

Decode gain is the median over three paired repeats, comparing to the
mean of the two controls for each repeat. Prose gained 0.18–0.70%
by that calculation. The cold prefill cohorts each processed 33,282
tokens with zero prefix hits. At C8, rank-local reads fell from 28.90
GiB to 24.70 GiB with even growth and 22.79 GiB with tuned growth.
Whole-run decode expert payload fell from 110.22 GiB/rank to 83.57
and 86.44 GiB respectively. Post-run `MemAvailable` was 7.20–7.73 GiB
in controls and 5.74–6.27 GiB in the treatments.

For these specific workload units, even growth recovered tuned growth's
cold-prefill advantage after roughly two to five C1 code cohorts, or
one to four C4 code cohorts. At C8 tuned completed two of three code
cohorts faster and also finished cold prefill faster. The comparison
uses 128-token cap code and sequential cohort costs. Longer mixed
decode can change the crossover.

### Retain EXL3 expert payloads from decode misses

On a paged target, a cold expert is read directly into the shared
staging arena. The next layer can overwrite it, even if the next
token will need exactly the same expert in the original layer.
Retain a small, rank-local LRU keyed by layer and expert. Demand
reads fill 36 mapped slots directly at 8.44 MiB each on this
checkpoint, for 303.75 MiB per rank. A hit can enter the existing
ready-wave scheduler while other demanded reads are in flight.
There are no prefetch reads or extra expert payload copies.

The graph keeps its resident bindings. Only the cold service
stream sees a patched per-layer table. Upload one contiguous span
from the lowest selected cold expert ID to the highest, including
fallback staging slots. Excluded experts and the shared expert
never index the table on this stream. The upload can overlap the
resident wave. On the incumbent replay the span carries 7.3%,
12.4%, and 22.4% of a full table at C1, C4, and C8 respectively.
At C8 that removes 1.39 MiB of metadata movement per target pass.
Based on the earlier full-table transfer at 4.4–4.7 µs, even
eliminating all 11.3 calls per C8 pass would save only 50–53 µs
of transfer time before overlap. The main hypothesis remains
less exposed SSD time. All touched and newly filled slots are
protected through their kernels and promotion copies. When all
slots are protected, further demand reads use ordinary staging.
Successful promotion drops any retained copy. Failed service
drains submitted I/O and GPU work before clearing the LRU.

Replay both ranks' route and promotion streams with the LRU
cleared at each workload boundary. The table gives savings on
repeat two under that reset, using the same 36 physical slots as
the prototype. The main resident mask and promotions follow their
original policies in each arm.

| Main residency policy | Decode payload bytes saved | Layer visits with no remaining SSD reads |
| --- | ---: | ---: |
| Incumbent | 35.60% | 285 of 1,140 read-bearing visits |
| Decode-frequency tie-breaker | 32.09% | 202 of 1,052 read-bearing visits |

At the same 303.75 MiB startup budget, adding 39 experts chosen
from the first repeat's misses saved 9.38% of held-out decode
bytes and 4.74% of read-bearing visits under the incumbent
policy. With frequency enabled, the equivalent startup choice
saved 12.94% and 7.03%. Startup residency can also help prefill
and execute inside the resident graph wave. In the capacity
sweep, 24 retained slots saved 19.29% of incumbent decode bytes,
36 saved 35.60%, and 48 saved 44.60%. Most of the headroom
beyond 24 slots came from C8.

The same replay gives little reason to add prefill lookups to
the 36-slot path. Across the captured prefills, only 0.66% of
required cold payload was already retained. Just one of 1,490
read-bearing layer visits would avoid SSD reads altogether.
Admitting every prefill miss into that pool reduced prefill
read bytes by 0.01% in the same replay. A 3 GiB pool saved
23.21% of bytes but removed SSD reads at only 6.11% of those
visits. That larger design needs a separate memory and
critical-path comparison with primary residency.

Apply rank-local I/O-only gate costs to transitions with at least
eight timing samples per nonzero read-count bucket. This projects
0.56–1.04 ms/pass locally at C4 and 0.66–1.58 ms/pass at C8 with
the incumbent policy. C1 prose had no retained hits in this
repeat. The projection still charges service execution for
retained experts and omits unsupported transitions, changes in
contention and peer-rank effects. All three projections retain
their file ordering for the coalesced and split-reader paths.

The two-rank gate trace shows why independent read savings need a
consumer check. Match each read-bearing layer to the next TP fold.
Measure arrival on each rank from its preceding fold's completion.
The later-arrival prediction agrees with the fold imbalance in
81/81, 150/150, and 87/89 C1, C4, and C8 comparisons with fold
durations at least 50 µs apart. The rank with the longer arrival
interval changes across layers.

| Width | Remove observed read-only span on rank 0 | On rank 1 | On both ranks | Top fifth of read visits' share |
| --- | ---: | ---: | ---: | ---: |
| C1 | 1.02 ms/pass | 0.87 ms/pass | 12.57 ms/pass | 32% |
| C4 | 1.88 ms/pass | 1.60 ms/pass | 12.08 ms/pass | 46% |
| C8 | 0.95 ms/pass | 0.32 ms/pass | 2.71 ms/pass | 75% |

This short-code projection compares the maximum of the two local
arrival spans before and after removing only the observed I/O-only
time. It assumes the prior fold retires together and holds launch,
service GPU, and promotion work fixed. The trace predates the
retained-slot path. The table describes a possible opportunity for
those captured reads, with no measured retention speedup implied.

### Compare retained-slot admission policies

With 36 slots and primary residency held fixed, replay every decode
wave in serving order on both ranks. Protect current hits and fills
until the wave retires and drop entries on primary promotions. Plain
LRU reproduces the current policy. Compare it with protected tiers
of 12 and 24 slots and second-demand admission windows of 1, 4, and
16 visits to the same layer. Also test the 16-visit policy only
when at least six request owners are active.

| Startup mask | C8 repeat-two payload saved by LRU | Six-or-more-owner second-demand policy | Optimistic 36-slot limit |
| --- | ---: | ---: | ---: |
| Incumbent | 34.57% | 39.08% | 59.27% |
| Even +1.5 GiB | 43.07% | 42.15% | 61.15% |
| Tuned +1.5 GiB | 41.71% | 40.75% | 60.54% |

The denominator is what each startup mask would read with retention
disabled. The second-demand policy cut retained fills from 1,309 to
607 across the incumbent repeat-two decode groups. In C8, its
read-bearing visit savings moved from 24.12% to 25.08%. Projecting
the 177 of 246 changed visits with timing coverage yields 0.18–0.24
ms/pass of additional local I/O savings. The same projection gives
small losses for both grown masks. No protected-tier variant
consistently improves read-bearing visits over LRU.

The limit uses all future cold demands and selects weighted
intervals between consecutive accesses while respecting the slot
count. Promotions end an interval. The solver allows a slot to
change owner at a shared wave boundary, which relaxes the current
in-flight constraint. Tiny exhaustive cases verified the solver.
The remaining C8 gap is a payload opportunity under an optimistic
schedule. The replay supports keeping LRU for the serving brackets
and revisiting admission with longer, diverse traces.

A recency-weighted frequency policy increases an expert's score when
the primary cache misses it. History decays over eight layer sweeps,
and an additional two-sweep age penalty prevents older entries from
holding slots indefinitely. On a full pool, compare the new entry
against the lowest scored eligible victim before admitting it.
This policy read the fewest bytes in repeat one under all three
startup masks. On repeat-two C8, payload savings rose from 34.57%
to 40.57% for the incumbent and by less than 0.5 percentage point for
each grown mask. Read-bearing visits fell on the incumbent and rose
slightly on the grown masks. The covered timing projection adds
0.17–0.23 ms/pass of local I/O savings on the incumbent, is flat on
even, and loses 0.03–0.04 ms/pass on tuned. A recent-interval predictor
reduced fewer read-bearing visits than LRU on the incumbent. Keep
the runtime comparisons on the same LRU and revisit these policies
once longer trace evidence is available.

`DGPP_EXL3_RETAIN_DECODE_MISSES=1` opts in on the prepared
paged TP2 target. The host checks cover mixed retained and SSD
completions, failure retirement and slot protection. The serving
comparison holds adaptive speculation and main residency fixed
through the C1/C4/C8 controls and checks actual reads, accepted
tokens, completed output, prefill and the C4 tool turn.

The short private bracket completed on binary `c0f15bcc1d36`
from source base `f56957550a87` and its working-tree snapshot.
All 78 fixed-output requests, eight tool-turn outputs and
position-specific speculation matched. Both ranks stayed at zero
swap and reconciled their operation streams.

| Width | Code engine tok/s, opening / retained / closing | Prose engine tok/s, opening / retained / closing |
| --- | ---: | ---: |
| C1 | 27.36 / 28.44 / 27.12 | 41.90 / 41.81 / 41.04 |
| C4 | 92.93 / 97.10 / 92.90 | 83.28 / 83.03 / 83.49 |
| C8 | 133.66 / 134.68 / 133.61 | 97.11 / 98.17 / 97.07 |

The median is across three 128-token repeats. Every code repeat
and every C8 prose repeat beat both controls. The first C1 prose
repeat was slower by 7.73 ms/pass against the control mean with
the same file reads. Subsequent C1 and C4 prose results were
mixed. Whole-run decode payload was 153.81 / 134.72 / 153.55
GiB per rank. The treatment recorded 2,467 retained hits and
17,951 direct fills. The tool cohort completed in 25.23 s in
the treatment versus 25.66 s and 25.28 s for the two controls.

Retained service entered 9,810 layers and uploaded 373.59 MiB of
views per rank, about 39 KiB per upload across the whole boot.
There were 9,814 and 9,815 miss-service layers in the controls.
The graph can therefore still enter service after some or all
cold payload is available in retained memory. A staged mapped
view-table variant keeps the same host build and waits for the
previous service event before updating the table. It lets the
service kernels read the table directly and records published
view bytes and file-free service layers by live requests and
target rows. The new architecture needs a native parity and
consumer-time check before any promotion.

### Shorten the final target head prefetch handoff

The two-rank 32K and 64K traces contain 169 complete
steady target graphs. For each graph, identify the 505-block
6-bit vocabulary projection and the final prefetch by graph
node creation order. The side-stream prefetch completed a
median 68–99 µs after the last main-stream work preceding
the join, depending on context, concurrency and rank. The
normalization chain then used another 14–19 µs before
activation rotation. The projection itself took 0.99–1.07 ms
by median. Its 248.2 MB of weight payload per rank corresponds
to 232–251 GB/s of effective payload rate. That ratio includes
any cache reuse. The advertised memory bandwidth gives a
0.91 ms floor for reading the complete payload from DRAM.

The staged comparison changes only the paged EXL3 target
head window. Moving the join after normalization can hide
roughly 14–19 µs per pass if overlap leaves normalization
unchanged. Halving or disabling the last window targets the
larger wait, with a possible cost when the projection fetches
the unprefetched weights. Measure the complete interval
through candidate publication to distinguish these effects.
The same-binary bracket runs ordinary, late join, half
window, off and ordinary again on the warmed 32K mixed
128/384/768-token workload at C1/C4/C8. Draft lookahead,
layer prefetch, and the head arithmetic stay fixed. Verify
exact output and reconcile speculative work and disk reads
before attributing a change in pass time. Serving is queued.

### Split the added expert budget between residency and retention

Both ranks' saved routes support a mixed allocation. Replay the original
promotion policy with each startup mask, then apply the serving
`Exl3RetainedSlots` policy to decode misses. The independent C++ check
matched every retained hit and staging fallback on both ranks, with and
without clearing the retained slots at workload boundaries. Prefill
promotions invalidate retained copies in both replays.

Each row uses 1,535.625 MiB per rank for added expert payload capacity.
The split uses 1,231.875 MiB of extra startup residency and 303.75 MiB
for 36 retained slots. Staging, page padding, and service views are
additional and need to be accounted for in the boot memory receipts.

| Allocation | Repeat-two decode bytes saved | Decode read-bearing visits avoided | C8 prefill bytes saved |
| --- | ---: | ---: | ---: |
| All even startup | 26.94% | 24.04% | 14.88% |
| All tuned startup | 23.72% | 18.60% | 21.89% |
| Even startup plus 36 retained slots | 52.76% | 40.96% | 13.47% |
| Tuned startup plus 36 retained slots | 51.43% | 39.56% | 19.72% |
| Tuned startup plus 72 retained slots | 57.77% | 42.54% | 18.02% |
| All 182 retained slots | 62.62% | 46.40% | 0% |

Savings use the incumbent as the reference and the table keeps retained
slots warm across workload cells. Clearing them at each boundary still
saves 52.35% of decode bytes for the even 36-slot split and 51.12% for
the tuned split. The second repeat shares prompt material with the
placement inputs. It measures reuse on repeat execution of this workload.

For the even split, previously measured read-count buckets with eight
or more samples project an incremental 0.34–0.44 ms/pass of local I/O
savings at C4 and 0.46–0.91 ms/pass at C8 over all-even startup. The
projection leaves unsupported transitions out, including 158 of 489
changed visits in the C8 prose cell, and does not account for peer-rank
waits or changes in resident and miss-service GPU work. C1 prose projects
a small loss from the split. The 36-slot serving comparison should
measure the miss-service release and next target pass before deciding
whether to test the split against equal-budget startup residency.

### Bound the staging memory opportunity

The incumbent reserves one 869.0625 MiB staging arena per rank. Its
size is the largest sum of cold expert payloads in any single layer.
Each layer assigns fixed staging offsets to those physical slots.
Measure complete demand packets on both ranks, including routed
padding rows when the engine executes them. The captured ranks agree
on every phase's payload histogram.

| Phase | Largest demanded payload in one layer visit |
| --- | ---: |
| C1, C4, C8 decode, repeat two | 25.31, 33.75, 59.06 MiB |
| C1, C4, C8 prefill | 540.00, 506.25, 438.75 MiB |

A compact 512 MiB arena would require another wave on two of 1,240
captured prefill visits. A compact 540 MiB arena could carry every
captured evaluation prefill packet in one wave and leave 329.0625 MiB
of the current allocation, enough payload space for the 36-slot
retained pool. These are packet footprints. Current reads still use
fixed physical offsets and can write anywhere in the arena. Compact
placement requires consistent remapping for direct read destinations,
kernel views, and promotion sources. Larger packets need a safe
overflow path. Test whether any released memory pays for the extra
view work and scratch-reuse fences before reducing the allocation.

The existing fixed offsets also support a smaller change. Place the
36 retained slots in the last 303.75 MiB of the current arena. Keep
prefill destinations fixed and invalidate only the slots intersecting
each impending staging write. Decode packets with at most 36 cold
experts fit through the existing retained service-view path. A larger
packet can use all of ordinary scratch, invalidating the slots it
overwrites before submitting the reads.

Replay the actual physical staging locations after every resident
promotion. At incumbent capacity, prefill touched the borrowed tail in
355 trace visits and evicted 86 occupied retained slots. The projected
repeat-two decode byte savings using standalone versus aliased storage
were 28.57% versus 28.57% at C1, 45.89% versus 45.89% at C4, and 34.57%
versus 34.51% at C8. The 36 retained slots fit every recorded decode
miss packet. The small C8 difference is consistent with the same
decode I/O savings as standalone retention, with the new invalidation
work on the prefill host path. Longer interleaved prefill and decode
remain unmeasured.

The prototype keeps the standalone mode for a same-binary comparison.
It uses existing stream retirement points and covers direct prefill,
eager staging and paged decode writes. A host boundary test covers
partial slot overlap and verifies that untouched hits survive. Before
promoting the alias, compare exact output, promotion ordering, exposed
read-to-consumer time and available memory against dedicated slots.
