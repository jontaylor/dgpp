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
