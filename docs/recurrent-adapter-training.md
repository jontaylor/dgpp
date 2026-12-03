# Training recurrent DeepSeek adapters on two GPUs

The layer pipeline trains a one-pass adapter control and a two-pass recurrent adapter against the same frozen DeepSeek-V4.1-Flash-1017 MXFP4 checkpoint. The coordinator reads the cached layer-20 inputs, runs the first stage, and applies the upstream trainer's Adam updates. The second GPU runs the remaining layers, loss and backward pass. Each GPU keeps its expert weights and backward tapes locally. The training protocol uses TCP on the configured inter-host link.

The two arms retain separate optimizer state. When their checkpoint steps differ, the coordinator advances the earlier arm until they align. At an aligned step, both arms use the same frozen states and sparse teacher targets for each example. Rows enter the optimizer in their original order.

The layer pipeline is experimental. Before resuming a training campaign with a new stage split, tape policy or overlap budget, replay the same optimizer checkpoint and rows on both trainers. Compare each row’s expert routes, first loss and adapter gradients, including the recurrent entry gradients. The backward pass has run-to-run variation, so measure reference repeats on those rows. Check held-out token log probabilities and the first update after a staggered restart. Measure the time until both optimizer updates finish on the short and long rows.

## Running a resumed campaign

Both hosts need the pinned MLX trainer, the DGPP recurrent training scripts, the same verified row file and both original training manifests. The upper stage needs its assigned experts, dense projections and output head. The coordinator needs its assigned layers, the boundary-20 entries and an optimizer checkpoint for each arm. Pass the control manifest and checkpoint first in each pair.

Start the upper stage on its private fabric address and the coordinator on the other GPU. The coordinator can load its own layers while the upper stage starts.

```bash
python tools/recurrent_training/layer_pipeline.py upper \
  --upstream "$TRAINER" --pack "$CHECKPOINT" --rows "$ROWS" \
  --manifest "$CONTROL_MANIFEST" "$RECURRENT_MANIFEST" \
  --address "$UPPER_ADDRESS" --peer "$COORDINATOR_ADDRESS"

python tools/recurrent_training/layer_pipeline.py coordinator \
  --upstream "$TRAINER" --pack "$CHECKPOINT" --rows "$ROWS" \
  --manifest "$CONTROL_MANIFEST" "$RECURRENT_MANIFEST" \
  --address "$UPPER_ADDRESS" --entries "$ENTRIES" \
  --resume "$CONTROL_CHECKPOINT" "$RECURRENT_CHECKPOINT" \
  --until 617 --out "$OUTPUT"
```

`--split-layer` specifies the first layer on the upper GPU and defaults to 30. Both stages must use the same split. `--side-tokens` sets the maximum row length for retaining attention and FFN intermediates during backward. Its default of zero recomputes those intermediates. `--ffn-side-tokens` independently permits keeping the smaller FFN-side tape on longer rows. `--overlap-tokens` on the coordinator bounds the combined lengths of outstanding lower-stage tapes and defaults to 2,048. Larger settings require additional unified memory.

`--expert-tape-tokens` retains the routed gate and up projection outputs for backward through the specified row length. `--expert-tile-rows` permits multiple token slots for the same expert in one quantized matrix tile. It accepts 1, 2, 4, 8 or 16. The trainer reduces the tile width on sparse routes until at least half the slots contain real work. It restores the original slot order before combining expert outputs. The defaults are zero retained rows and one slot per tile.

Each arm writes upstream-compatible checkpoints under its own output directory. The trainer validates every 32 updates and exports adapters at steps 32, 128, 300 and 617. Sending `SIGUSR1` to the coordinator requests a checkpoint after the current optimizer update. The `pipeline_step` record reports the elapsed optimizer time for the active arms together, the number of unique input tokens and the upper-stage call timings. For aggregate throughput, multiply the unique token count by the number of active arms and divide by the paired optimizer time.

## Diagnosing numerical differences

`tools/recurrent_training/probe_layer_backward.py` wraps a private trainer invocation. It captures one selected layer's backward inputs, preserves BF16 bit patterns, reloads and verifies those tensors for each replay, and compares repeated recomputation with retained FFN, attention and combined intermediates. `--skip` selects a later backward visit to that layer. The probe exits before applying the optimizer update. Its output includes full tensors, primitive inputs and outputs, the invocation, upstream source hashes, MLX package and binary identities, GPU identity and checkpoint metadata hashes. An upstream checkout revision is recorded when available.

Pass the original runner and all its arguments after `--run`, including the runner's own `--` separator. Run against a separate output directory and a completed checkpoint. `--capture <directory> --pack <checkpoint>` replays the saved backward inputs using a local resident expert bank.

`compare_gradient_receipts.py` compares complete per-row gradient receipts and replays the external trainer's pure NumPy clipping and Adam functions. Supply every receipt in optimizer accumulation order. `--verify-updated` checks that the reference replay exactly reproduces the saved post-update parameter file. Report absolute error, reference norm and relative L2 separately for gradients, parameter updates and resulting parameters. A difference beyond reference-repeat variation requires classification before attributing it to incorrect arithmetic.

## Attributing idle intervals

`trace_training.py` wraps a real trainer invocation and records a bounded number of optimizer steps. It timestamps the existing block phases, expert calls, host conversion, sends and receives. Expert-call records include the service's compute and queue counters. After `--steps` updates, the wrappers stop collecting events. The trace does not change admission or operation order.

Correlate these timestamps with GPU counters from both hosts. A gap between kernels in a trainer-only CUDA profile can contain expert-service work. The pipeline's `roundtrip_s` excludes host encoding, executor queueing and consumer-side decoding, so it cannot alone account for the full critical path. GPU activity, SM activity and completed optimizer throughput describe different quantities.

## Reusing frozen validation

`spark_trainer.py --reuse-frozen-validation` caches the one-pass frozen stem
score within the process for identical validation rows, prefix entries and
batching. The trainer still evaluates all depths that use the current adapter.

## Expert-service placement

The expert-service trainer routes each layer through the `owners` map in its
`--expert-peers` file. An expert service accepts `--layers` followed by explicit
layer numbers; this overrides its positional first/last range. Without this
option, ownership remains the inclusive contiguous range. Use measured service
compute and queue times when balancing ownership, while accounting for the
trainer work on each GPU. Exchanging equal-sized banks preserves weight memory
usage. The layer's original resident/selected-expert policy remains unchanged.

Change both ownership maps and service layer lists together at a checkpoint
boundary. Ensure the destination has the full expert tensors, not just a
dense-only checkpoint shard. Compare complete matched optimizer updates before
retaining a placement; service compute totals alone do not establish a gain.

## Splitting a routed expert layer across both GPUs

`expert_parallel_service.py` serves whole MXFP4 experts from both ranks for the
same layer. Each rank loads experts assigned by the parity of the expert ID.
The two ranks gather the per-slot results and restore the stock reduction order
for forward outputs, input gradients and route-weight gradients.

Launch the service on both ranks in one MLX NCCL world. Pass the same
`--layers`, `--addresses`, `--port` and `--worker-port` on both, with each
rank's local verified checkpoint and a local `--ready` path. Rank zero accepts
trainer requests at `--port`. Rank one accepts the rank-zero connection at
`--worker-port`. Point `owners` to the rank-zero address for split layers and
use the optional `ports` map in the expert peers file to override the default
port for those layers. The trainer uses the same forward and backward protocol
for split and unsplit services.

When launching each process directly, set `MLX_WORLD_SIZE=2` and assign
`MLX_RANK=0` or `MLX_RANK=1`. Set `NCCL_HOST_IP` to rank zero's fabric address
and choose a common `NCCL_PORT` distinct from the two service ports. With a
containerized RoCE run, expose the RDMA device and verify the selected NCCL
transport before comparing timings.

`probe_expert_parallel.py` compares a frozen `moe_backward` input capture from
`probe_layer_backward.py` against the split and stock paths. Launch it on
both ranks with the same `--layer`, `--capture` and repetition count.
The probe reports timings per rank, stock repeat variation and output
comparisons. Include any stock expert-service hop in the comparison by passing
`--peer` and `--peer-port`.

## Running the whole training step with TP2

The end-to-end TP2 trainer is experimental. Launch
`spark_trainer.py --tp2-expert-pack` on both ranks in the same MLX NCCL
world. Give both ranks the same arm, data, seed, optimizer settings and resume
checkpoint, and give each rank its own output directory. The expert pack must
use the same checkpoint index as the trunk. Each rank reads its owned expert
weights from that pack.

Both ranks run the same optimizer step. They split sparse attention by heads,
the first output projection by whole attention groups, and the routed banks by
whole experts. The two ranks compute the shared expert's gate and up
projections in parallel using whole matrices. The vocabulary head is split by
vocabulary in forward. Its backward assigns whole token chunks alternately
to the two ranks to preserve the stock BF16 transpose GEMM. The query latent
and shared KV projections keep the stock matrix shapes on both ranks. The
final attention output and shared-expert down projections retain their stock
shapes. Attention backward assigns whole query tiles to alternating ranks and
combines their window gradients in the stock overlap-add order. Rank 0 runs the
stock attention backward when it needs a compressed-KV gradient or the
nondeterministic reduction. Whole shared-expert backward chunks alternate
between ranks. The trainer retains the existing residual, routing, LoRA and
Adam representations.
`DGPP_TP2_ATTENTION_TILE_GROUP` sets the number of independent sparse
attention forward tiles evaluated together per rank. The default is 1.
Larger groups reduce host synchronization and increase temporary memory use.
Each tile retains its original query rows, causal offsets and arithmetic.
`DGPP_TP2_REUSE_BACKWARD_ATTENTION=1` enables an experimental low-memory
backward path that keeps the first recomputed attention output for the
current layer. Both ranks compare the query and window before reusing that
output at the second call. A mismatch causes both ranks to recompute it.
`DGPP_TP2_ORDERED_EXPERT_GRADIENT=1` enables experimental expert input
gradient accumulation in ascending expert order. Both ranks reconstruct
the same slot contributions and round each addition in the activation
dtype. This makes the addition order independent of CUDA's scheduling of
atomic updates.
Each rank verifies the replicated adapter state and rejects a divergent update.
Check that the two saved checkpoints agree before choosing a resume checkpoint.
The trainer consumes the same frozen prefix entries at the training boundary.
Matching TP ranks can still differ from stock. Changing the projection GEMM
shape can affect rounding before FP8 activation quantization and change route
selection. Compare routes and gradients with the stock path.

Run `probe_tensor_parallel.py --upstream <trainer>` on both ranks to check the
dense, attention and vocabulary forward and backward primitives. Compare a
complete optimizer update against the stock trainer before using TP2 to resume
a campaign. Include both arms in throughput comparisons because TP2 uses both
GPUs for each arm.
