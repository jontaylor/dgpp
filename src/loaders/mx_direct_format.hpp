#pragma once
// Hardware-facing MX direct v1. All offsets are little-endian, absolute byte
// offsets from a 16-byte-aligned blob. The two matrices are native W13/S13
// (2*I,H) and W2/S2 (H,I), I rank-local. No floating-point operations.
#include <cstdint>

namespace dgpp::mx_direct {
inline constexpr uint32_t kMagic = 0x3144584d;  // MXD1
inline constexpr uint32_t kFlatMagic = 0x3146584d;  // MXF1
inline constexpr uint32_t kFlatCompactScales = 1;
inline constexpr uint32_t kVersion = 1, kRaw = 1, kAlignment = 16;
struct Matrix {
  uint32_t rows, cols, stage_n64, stage_k16;
  uint32_t directory, dictionary, scale_base, exception_groups, literals, literal_count;
  uint8_t palette[4];  // distinct increasing native E8M0 low nibbles
  uint32_t reserved;
};
struct Header {
  uint32_t magic, version, header_bytes, blob_bytes;
  uint32_t hidden, intermediate, native_bytes, native_record_bytes;
  Matrix matrix[2];
};
struct ScaleExceptions {
  uint32_t mask, first_literal;
};
static_assert(sizeof(Matrix) == 48 && sizeof(Header) == 128 && sizeof(ScaleExceptions) == 8);

// MXF1 uses this same Header and stage geometry with binding [blob, blob_bytes, 1].
// Body order is W13, S13, W2, S2. Matrix.directory points directly to the
// complete native K16 weight byte plane. Matrix.scale_base points to its single
// native-order scale plane. All starts and the end are 16-byte aligned, padding
// is zero. dictionary, exception_groups, literals, literal_count and palette are zero.
// reserved=0 stores every native scale byte. reserved=1 stores each consecutive
// native LE u32 as one LE u16. Number source nibbles 0..7 from least significant.
// Two-bit slots 0..7 contain (nibble-7) in source order 0,2,1,3,4,6,5,7, matching
// pack_scales. Example: 0xa987789a -> 0xd827. Any nibble outside 7..10 selects
// reserved=0 for that entire matrix. The code plane always has rows*cols/2
// bytes; the scale plane has rows*cols/64 bytes (ordinary) or /128 (compact).
//
// MXD1 layout follows.
// N64/K16 slab index, nt=logical native row/64 and kt=K-coordinate/16:
// P=stage_n64, Q=stage_k16; stage=(nt/P)*(cols/(16*Q))+kt/Q;
// slab=stage*(P*Q)+(kt%Q)*P+nt%P. Scale unit for that slab:
// u=stage*(P*Q/2)+((kt%Q)/2)*P+nt%P. Standard shapes use (P,Q)=(2,8)
// for W13 and (4,4) for W2; a smaller divisor is recorded on other shapes.
// Directory has rows*cols/1024 + 1 LE u32 entries. Low bit of entry marks
// raw; start=entry&~15u. Next start minus this start is the physical extent.
// Raw slab is exactly 512 native bytes (32 native contiguous uint4 vectors).
//
// Coded slab layout, v=0..31 native uint4 index, j=0..15 native byte index:
//   +0   u64 base[32]; nibble j = head[2:0] | (native low-nibble sign<<3).
//   +256 u32 flags[32]; low16 bit j is head bit3, high16 bit j is head bit4.
//   +384 u16 sign_hi[32]; bit j is native high-nibble sign.
//   +448 u32 prefix; bits 0..9,10..19,20..29 give starting residual bit for
//        vectors 8,16,24. Vector 0 starts at zero. Bits 30..31 are zero.
//   +452 variable LSB-first residual stream, rounded to u32, then one zero
//        u32 guard and zero pad to 16. For flags masks M=head4 and L=M&head3,
//        vector length = popc(M)+popc(L). Add lengths of preceding vectors in
//        the same group of 8 to its prefix. No dependency on decoded symbols.
//        Vector's bits = popc(M) low suffix bits (set bits of M in ascending
//        j), then popc(L) high suffix bits (set bits of L in ascending j).
//   h=(base_nibble&7) | (head3_j<<3) | (head4_j<<4). For h<16, rank=h.
//   For 16<=h<24, rank=16+2*(h-16)+suffix_low. Otherwise rank=
//   32+4*(h-24)+suffix_low+2*suffix_high. dictionary[scale_nibble*64+rank]
//   (16*64 u8) is the native magnitude pair with sign bits zero. OR in both
//   signs at bits 3 and 7 to restore the original byte, including signed zero.
//   The logical row choosing scale is (word%4)*16+word/16+8*(j%2), where
//   word=4*v+j/4. This is local to the N64 slab.
//
// Scale base is 16 bytes/unit: eight u16 words, two bits per permuted channel
// p in 0..63: id=(word[p/8]>>(2*(p%8)))&3. p=swap_scale_pair(transpose64(row))
// per b12x. Palette[id] gives the original scale nibble. If literal_count>0,
// exception_groups[u/32] (ScaleExceptions) marks exceptional units. For a set
// bit b=u%32 take literal index first_literal+popc(mask & ((1u<<b)-1)); its
// 32 bytes at literals+32*index are native b12x scale bytes, nibble from
// byte (p/8)*4+p%4, shift p&4. Its base unit is all zero. Otherwise the two
// exception offsets are zero and the entire scale plane is directly indexed.
}  // namespace dgpp::mx_direct
