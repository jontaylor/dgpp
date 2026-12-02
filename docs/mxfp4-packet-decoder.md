# MXFP4 packet format and verification

A rank-local MXFP4 packet archive stores the weights and scales of native V2 b12x expert records. MXB1 uses entropy-coded packets. MXD1 gives a compute block independent access to the slabs in its tile. MXF1 keeps each projection's FP4 codes contiguous and compresses its scales. All three formats preserve the original FP4 codes, including signed zeros, and the original scale for every group of 32 weights. The native V2 store supplies the reference bytes for the packer and device tests.

## Where decompression happens

| Serving mode | Resident representation | Work on a routed expert hit |
|---|---|---|
| Native V2 | FP4 codes and four-bit scale nibbles | The expert kernel reads native weights and scales. |
| `DGPP_MX_PACKET=admit` | Native V2 | The admission kernel expands a compressed SSD record once. Subsequent hits read native weights and scales. |
| `DGPP_MX_PACKET=1` | MXB1 | A GPU decoder reads the compressed record and writes a complete native expert to global scratch. The expert kernel reads that scratch. |
| `DGPP_MX_PACKET=1 DGPP_MX_PACKET_DIRECT=b12x` | MXD1 | On supported paths, the gate/up and down kernels read the encoded slabs and reconstruct FP4 codes and scales in their own thread block. |
| `DGPP_MX_PACKET=1 DGPP_MX_PACKET_DIRECT=b12x` | MXF1 | The same kernels read the original FP4 code plane in aligned vectors. The block expands compact scale selectors when it consumes the projection. |

On GB10, GPU global allocations share physical LPDDR with the CPU. A global scratch write followed by a read can cost bandwidth even when GPU kernels perform both operations. In the direct path, each warp stages a literal slab with a vector copy or reconstructs a coded slab on chip. Each slab covers 64 output channels and 16 K positions. A directory gives its location. Two slabs along K share a scale unit. Palette exceptions carry the original scale bytes. The direct b12x reader feeds the existing tensor-core arithmetic and ordered output reduction. The grouped native W4A8 prefill kernel has a reader for the same archive. [MXD1 layout](../src/loaders/mx_direct_format.hpp) · [b12x reader](../scripts/b12x_mx_direct.py) · [W4A8 reader](../src/kernels/moe_mxfp4_direct.cuh)

For each request, check the change in the rank metrics for direct expert executions and fallback expansions in **both** prefill and decode. An unsupported dispatch can read the same archive through a separate GPU materializer. Archive bytes, SSD reads, resident allocation and physical LPDDR traffic measure different things. Include independent GPU counters when attributing a throughput change to the memory bus. [Configuration and selection](configuration.md)

On GB10, `lts__d_sectors_fill_sysmem.sum × 32` gives the bytes refilled into
L2 from system memory. Check it on both ordinary CUDA memory and mapped
host memory with a known cold read and a warmed working set. Record
`lts__d_sectors_fill_device.sum` separately. To distinguish repeated
lookups from additional refills, also record `lts__t_sectors_op_read.sum`
and `lts__t_sectors_op_read_lookup_miss.sum` on the same routed batches.
The fill counters observe the L2 boundary. Time the operator and its first
dependent reduction with profiling disabled.

For speculative verification, count the pending token and offered drafts
from every active request. A full five-draft offer at concurrency 16
produces 96 target rows. Above b12x's 64-row capacity, use the wide
grouped verification setting to exercise the direct W4A8 reader and
compare it with native MXFP4 using the same activation precision.
Check per-rank canonical unpacks and fallback expansions at these widths.

Generate the direct grouped and paired b12x objects in the AOT directory before configuring the serving build. The export uses the same FlashInfer and CuTe versions as the stock b12x export.

```bash
python3 scripts/b12x_mx_direct.py --output "$DGPP_B12X_AOT_DIR" --routing grouped
python3 scripts/b12x_mx_direct.py --output "$DGPP_B12X_AOT_DIR" --routing paired
"$build_dir/mx_packet_pack" pack "$native_store" "$native_store.mxpacket.direct" --format direct
"$build_dir/mx_packet_pack" verify "$native_store" "$native_store.mxpacket.direct" --format direct
```

Use `--format flat` for both packing and verification to create MXF1. MXF1 and MXD1 use the same serving filename. Use a separate image directory to keep both archives. In MXF1, when all scale nibbles in a projection are in the range 7–10, a 16-bit word holds the eight two-bit selectors for one original 32-bit scale word. Other projections carry their native four-bit scale plane. The header identifies the encoding independently for gate/up and down. [Record layout](../src/loaders/mx_direct_format.hpp)

The dedicated MXF1 decode reader resolves the two projection bindings when the cache publishes an expert. The kernel can then load contiguous FP4 codes and the appropriate scale plane directly. To build it, export both routing modes to the same AOT directory before building the server.

```bash
python3 scripts/b12x_mx_direct.py --output "$DGPP_B12X_AOT_DIR" --routing grouped --flat-prebound
python3 scripts/b12x_mx_direct.py --output "$DGPP_B12X_AOT_DIR" --routing paired --flat-prebound
```

Set `DGPP_MX_PACKET_FLAT_PREBOUND=1` alongside `DGPP_MX_PACKET=1` and `DGPP_MX_PACKET_DIRECT=b12x` on both ranks. `MXF1_PREBOUND_LOADED` identifies the loaded kernels. `MXF1_PREBOUND_DISPATCH` records their first use on each path and `MXF1_PREBOUND_TOTAL` reports each path’s execution counts at teardown. The same MXF1 file serves both readers. [Decode dispatch](../src/kernels/sm12x_moe.cpp) · [Cache accounting](../src/loaders/expert_cache.cpp)

## On-disk and device layouts

The little-endian archive starts with a 4 KiB header followed by 64-byte index entries. Each entry identifies its native ordinal, layer, expert and chunk, plus the blob's file offset, exact byte length and sector-aligned extent. Read the whole extent for direct I/O and pass the exact blob length to the decoder. [Wire structures](../src/loaders/mx_packet_format.hpp)

Each MXB1 blob contains gate, up and down projections. Each projection has a four-entry scale palette, a 4 × 256 rANS lookup table and a packet directory. A packet starts on a 16-byte boundary and holds up to sixteen N64×K32 tiles. One warp decodes its 32 interleaved coder lanes. The weights occupy two native K16 slabs per tile. [CUDA decoder](../src/kernels/moe_mx_packet.cu)

| Packet flags | Scale plane | Weight plane |
|---|---|---|
| 0 | Two-bit palette IDs | 32 initial rANS states and their shared byte stream |
| 1 | Two-bit palette IDs | Verbatim native weight slabs |
| 3 | Verbatim packed scale nibbles | Verbatim native weight slabs |

For hidden width `H`, rank-local intermediate width `I` and `M = H × I`, the destination contains W13, S13, W2 and S2 in that order. Their lengths are `M`, `M/32`, `M/2` and `M/64` bytes. The GPU writes the useful native bytes. The V2 disk record also carries zero padding to the next 4 KiB boundary. [Native packed view](../src/kernels/moe_fp4_pack.hpp)

Call `prepare_moe_mx_packet_decode()` before a persistent demand gate or CUDA graph capture. Pass one `MxPacketDecode` descriptor or a host span of descriptors to `launch_moe_mx_packet_decode` on the stream that orders the consumer. Each source can be device or mapped host memory. Sources and disjoint destinations must be 16-byte aligned and live through stream completion. [Public interface](../src/kernels/moe_mx_packet.hpp)

## Pack and verify an archive

Set `build_dir` to the configured build directory, `native_store` to a rank's native V2 image and `packet_store` to the output archive path. The b12x consumer target requires the SM121 MX nibble-scale AOT export in `DGPP_B12X_AOT_DIR`. Build it explicitly alongside the packer and standalone test.

```bash
cmake --build "$build_dir" --target mx_packet_pack moe_mx_packet_test moe_mx_packet_b12x
"$build_dir/mx_packet_pack" pack "$native_store" "$packet_store"
"$build_dir/mx_packet_pack" verify "$native_store" "$packet_store"
```

`verify` reads back the archived blobs, checks their framing and checksums, decodes them, and compares the complete V2 records including disk padding. Add `--report FILE.tsv` to retain per-record sizes and digests. [Packer and verifier](../apps/mx_packet_pack.cpp)

## Verify a decode on SM121

```bash
"$build_dir/moe_mx_packet_test"
"$build_dir/moe_mx_packet_test" --archive "$native_store" "$packet_store" "$records" 0
```

The first command uses synthetic records to exercise rANS, both literal fallbacks and partial packets. The second accepts a complete matching archive, tests up to the first `records` experts and uses zero timing iterations. Both check every useful native byte, output guards, mapped and device input, graph replay and malformed inputs. Exit 0 means the checks passed. Exit 2 means the device test was skipped. [Device test](../tests/cuda/moe_mx_packet_test.cpp)

For standalone timings, replace the final zero with a positive iteration count. The output covers single and grouped launches and a native device-copy control. Output GB/s uses useful native bytes per elapsed second. Use `--refill-ab` in place of `--archive` to compare shared-memory and register refills with paired, alternating-order trials. Full-model decode and cold-prefill measurements use the serving campaign. [Serving measurement protocol](benchmarks.md#workload-and-timing)

## Verify the first b12x consumer

The consumer probe accepts one to six alternating `BLOB NATIVE` pairs for H=5120 and local I=1152. For each pair, extract exactly `ArchiveEntry::blob_bytes` at its `file_offset`. Select the corresponding V2 store record by `native_index`. The native input can contain the useful bytes alone or the full record including its zero page tail.

```bash
"$build_dir/moe_mx_packet_b12x" "$iterations" "$blob" "$native_record"
```

Use a positive iteration count. The probe runs a fixed one-row, top-six routing wave with one active route per supplied pair. It compares direct native bindings, a native device copy followed by b12x, and packet expansion followed by b12x. Before the first packet decode, it fills each execution slot with the bitwise complement of its native reference and clears the FP32 output. It then expands once, immediately runs gate/up, SwiGLU and down, and checks every expanded byte and every route-slot output byte against the native controls.

Require exit 0 and a `cold packet parity passed` line **before** `mode=packet_decode_b12x`. Its native-byte count must equal the sum of the useful expert sizes. Its route-slot count in bytes must equal `(top_k + 1) × H × sizeof(float)`, including the shared slot. The final line confirms that the timed paths also produced matching FP32 output. [Consumer diagnostic](../tests/cuda/moe_mx_packet_b12x_bench.cpp)
