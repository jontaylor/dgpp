#pragma once
// MX packet ABI v1. All integers are little endian. Wire structs contain only
// fixed-width fields and can be copied directly on the supported LE hosts.
#include <cstddef>
#include <cstdint>

namespace dgpp::mx_packet {

inline constexpr uint32_t kVersion = 1, kPage = 4096, kAlign = 16;
inline constexpr uint32_t kLanes = 32, kPacketTiles = 16, kScaleGroups = 64;
inline constexpr uint32_t kScaleIds = 4, kPrecision = 8, kSlots = 1u << kPrecision;
inline constexpr uint32_t kLower = 1u << 23;
inline constexpr uint32_t kTileCodes = 2048, kTileWeightBytes = 1024;
inline constexpr uint32_t kBlobMagic = 0x3142584d;  // "MXB1"
inline constexpr char kArchiveMagic[8] = {'D', 'G', 'M', 'X', 'P', 'K', 'T', '1'};
inline constexpr uint32_t kComplete = 1, kVerified = 2, kDirectTiles = 4;  // ArchiveHeader::flags
inline constexpr uint32_t kRawWeights = 1, kLiteralScales = 2;  // PacketHeader::flags

// A single <native-v2-path>.mxpacket. Index at 4096, records in native ordinal
// order. First extent begins at round_up(4096+record_count*64,4096). Each
// extent is round_up(blob_bytes,4096); all gaps, reserved and pad bytes zero.
// FNV-1a-64 (same offset basis/prime as V2) on the exact indicated byte span.
// kComplete means every native ordinal is present. kVerified attests that the
// encoder compared every restored byte, including the native 4 KiB page tail.
struct ArchiveHeader {
  char magic[8];
  uint32_t version, header_bytes, entry_bytes, flags;  // header_bytes=4096
  uint32_t rank, world, hidden, intermediate;          // intermediate is rank-local
  uint64_t native_records, record_count, native_file_bytes, native_index_hash;
  uint8_t checkpoint_sha256[32];
  uint64_t file_bytes, index_hash, max_blob_bytes, max_extent_bytes, sum_blob_bytes;
  uint64_t native_record_bytes, header_hash;  // hash of first 152 bytes
};
struct ArchiveEntry {
  uint32_t native_index, layer, expert, chunk, draft, blob_bytes;
  uint64_t file_offset, extent_bytes, native_checksum, blob_checksum, reserved;
};
static_assert(sizeof(ArchiveHeader) == 160 && offsetof(ArchiveHeader, header_hash) == 152);
static_assert(sizeof(ArchiveEntry) == 64 && offsetof(ArchiveEntry, file_offset) == 24);

// Each blob is independently transferable. All internal offsets are bytes
// relative to its beginning. Projection order is gate, up, down. Each table
// has 4*256 little-endian uint32 entries indexed by [scale_id][rANS slot].
// Entry = symbol | (cumulative_start << 8) | (frequency << 16).
// Each projection places its LUT, directory, zero alignment, and packets in
// succession starting immediately after the preceding projection (or header).
// Palette values are four distinct increasing native exponent nibbles
// (E8M0 byte = 0x70 | nibble). Each of the 16 FP4 symbols occurs with a
// positive frequency; LUT intervals increase in FP4 nibble order.
struct Projection {
  uint32_t tiles, packets, directory_offset, table_offset;
  uint8_t palette[4];
  uint32_t reserved[3];
};
struct BlobHeader {
  uint32_t magic, version, header_bytes, blob_bytes;
  uint32_t hidden, intermediate, native_bytes, native_record_bytes;
  Projection projection[3];
};
static_assert(sizeof(Projection) == 32 && sizeof(BlobHeader) == 128);

// Directory = packets+1 uint32 aligned offsets. The final offset is the end
// of this projection's last packet. Every packet begins on a 16-byte boundary.
// Tile t identifies (kg=t/(N/64), nt=t%(N/64)) in a projection: N=I, I, H
// respectively; K=H, H, I. Native W13/S13 use R=2I rows and row base B=0,I;
// W2/S2 use R=H, B=0. There are (N/64)*(K/32) tiles, 16 per packet except
// the final packet. Tile order is kg-major. Each tile is N64 x K32, i.e. two
// native K16 slabs of 128 uint32 words. Starting native weight word of half h
// is (((2*kg+h)*(R/64) + (B/64+nt))*128). The 32 native scale bytes start
// at (kg*R+B+nt*64)/2 relative to S13 or S2.
//
// PacketHeader, scale plane, weight plane of code_bytes, then zero pad to 16.
// Common scales use 8 LE uint16 words per tile. Permuted channel j uses ID
// (word[j/8] >> (2*(j%8))) & 3. The corresponding native byte is
// (j/8)*4+(j%4), nibble shift j&4. For logical row r within the tile, j is
// swap_scale_pair(transpose_scale_block(r)), exactly moe_fp4_layout.cuh.
// A packet containing an exponent outside the palette stores each tile's 32
// native scale bytes verbatim and both native weight slabs verbatim (flags=3).
// flags=1 also stores verbatim weights, with indexed common scales. Raw slab
// order is [tile][half][word]; code_bytes = tiles_in_packet*1024.
//
// flags=0: weight plane begins with 32 LE uint32 states, followed by a shared
// byte stream. For round q=0..64*tiles_in_packet-1 and lane l=0..31, decode
// tile=q/64, half=(q/32)%2, word=((q/8)%4)*32+l, nibble slot=q%8. The row
// selecting the weight model is (word%4)*16+word/16+((slot&2)?8:0). Given
// state x, use table[id][x&255], then x=freq*(x>>8)+(x&255)-start. If x is
// below kLower, consume one byte: x=(x<<8)|byte. Renorm bytes in each round
// are ordered by increasing lane. The last round restores all x to kLower
// and consumes the stream exactly. This order permits one coalesced uint32
// native write per lane every eight rounds; tiles never share a destination.
struct PacketHeader {
  uint32_t flags, code_bytes, reserved[2];
};
static_assert(sizeof(PacketHeader) == 16);

// With M=H*I, native byte spans are W13 [0,M), S13 [M,M+M/32), W2
// [M+M/32,M+M/32+M/2), S2 [M+M/32+M/2,3*M*33/64). The V2 record pads this
// final allocation to 4096 with zeros. GPU consumers only need native_bytes.
}  // namespace dgpp::mx_packet
