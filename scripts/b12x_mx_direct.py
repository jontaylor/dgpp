"""Export the TP2 b12x reader for directly consumable compressed MXFP4 codes.

Uses FlashInfer 0.7.4's b12x and CuTe DSL 4.8.1 with CUDA 13. The controller
can cross-export a GB10 GPU image with an AArch64 C wrapper without a GPU.
The generated objects use the ordinary DGPP grouped/paired b12x C ABI.
"""

import argparse
import ast
import os
from pathlib import Path
import sys
import textwrap
from types import SimpleNamespace
from unittest.mock import patch


# Matrix word offsets and slab encoding follow src/loaders/mx_direct_format.hpp.
# All directory/payload offsets are relative to the authenticated MXD1 blob.
DIRECT_BIND = """        direct_record = global_addr == Int64(1)
        tile_record = False
        compact_scales = False
        blob_words = scales_addr // Int64(4)
        if (global_addr != Int64(0)) & (not direct_record):
            mx_direct_trap()
        if direct_record:
            if scales_addr < Int64(128):
                mx_direct_trap()
            header = cute.make_tensor(cute.make_ptr(Uint32, payload_addr, cute.AddressSpace.gmem, assumed_align=16),
                                      cute.make_layout((32,)))
            m = Int32(20 if self.mul_topk_weights else 8)
            tile_record = header[0] == Uint32(0x3144584d)
            flat_record = header[0] == Uint32(0x3146584d)
            if tid == Int32(0):
                if (((not tile_record) & (not flat_record)) | (header[1] != Uint32(1)) |
                    (header[2] != Uint32(128)) | (header[3].to(Int64) != scales_addr) |
                    (header[4] != Uint32(5120)) | (header[5] != Uint32(1152)) |
                    (header[m] != Uint32(self.size_n)) | (header[m + Int32(1)] != Uint32(self.size_k)) |
                    (header[m + Int32(2)] != Uint32(self.tile_n // 64)) |
                    (header[m + Int32(3)] != Uint32(self.tile_k // 16))):
                    mx_direct_trap()
            global_addr = payload_addr
            if tile_record:
                dictionary = header[m + Int32(5)].to(Int32)
                src = cute.make_tensor(cute.make_ptr(Uint32, payload_addr + dictionary.to(Int64),
                                                     cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((256,)))
                extra = smem_base + Int32(self.mx_direct_shared)
                st_shared_u32(extra + tid * Int32(4), src[tid])
                if tid < Int32(7):
                    st_shared_u32(extra + Int32(1024) + tid * Int32(4), header[m + Int32(4) + tid])
                cute.arch.sync_threads()
                scales_addr = payload_addr
            else:
                codes = header[m + Int32(4)].to(Int64)
                scales = header[m + Int32(6)].to(Int64)
                flag = header[m + Int32(11)]
                compact_scales = flag == Uint32(1)
                if tid == Int32(0):
                    weight_bytes = Int64(self.size_n * self.size_k // 2)
                    scale_bytes = Int64(self.size_n * self.size_k // 64)
                    if compact_scales:
                        scale_bytes = scale_bytes // Int64(2)
                    if ((codes < Int64(128)) | ((codes & Int64(15)) != Int64(0)) |
                        (scales != codes + weight_bytes) | (scales + scale_bytes > scales_addr) |
                        (flag > Uint32(1))):
                        mx_direct_trap()
                scales_addr = payload_addr + scales
                payload_addr = payload_addr + codes
"""

DIRECT_INTRINSICS = '''@dsl_user_op
def mx_direct_trap(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "trap;", "", has_side_effects=True, is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)

@dsl_user_op
def mx_direct_prefix8(n: Uint32, *, loc=None, ip=None):
    # PTX segment mask 24 selects four independent eight-lane prefix scans.
    return Uint32(llvm.inline_asm(T.i32(), [n.ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 a,b; .reg .pred p; mov.u32 a,$1; "
        "shfl.sync.up.b32 b|p,a,1,0x1800,0xffffffff; @p add.u32 a,a,b; "
        "shfl.sync.up.b32 b|p,a,2,0x1800,0xffffffff; @p add.u32 a,a,b; "
        "shfl.sync.up.b32 b|p,a,4,0x1800,0xffffffff; @p add.u32 a,a,b; sub.u32 $0,a,$1; }",
        "=r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))

@dsl_user_op
def mx_direct_scale_bytes(palette: Uint32, ids: Uint32, *, loc=None, ip=None):
    # Four low or high nibbles, one per output byte; select four palette bytes.
    return Uint32(llvm.inline_asm(T.i32(), [palette.ir_value(loc=loc, ip=ip), ids.ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 a,b; shl.b32 a,$2,4; or.b32 a,a,$2; and.b32 a,a,0x0f0f; "
        "shl.b32 b,a,2; or.b32 a,a,b; and.b32 a,a,0x3333; prmt.b32 $0,$1,0,a; }",
        "=r,r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))

@dsl_user_op
def mx_direct_lookup(address: Int32, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(), [address.ir_value(loc=loc, ip=ip)], "ld.shared.u8 $0, [$1];",
        "=r,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))

@dsl_user_op
def mx_direct_funnel(lo: Uint32, hi: Uint32, shift: Uint32, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(), [a.ir_value(loc=loc, ip=ip) for a in (lo,hi,shift)],
        "shf.r.wrap.b32 $0,$1,$2,$3;", "=r,r,r,r", has_side_effects=False, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))
'''

DIRECT_STAGE = '''    @cute.jit
    def _mx_direct_scale(self, blob: cute.Tensor, meta: Int32, unit: Int32, lane: Int32):
        # Lane v needs the native permuted four-byte scale word at v // 4. It
        # describes both logical rows for each of that lane's four weight words.
        within = lane // Int32(4)
        result = Uint32(0)
        literal = False
        exceptions = ld_shared_u32(meta + Int32(12)).to(Int32)
        if exceptions != Int32(0):
            at = exceptions // Int32(4) + (unit // Int32(32)) * Int32(2)
            mask = blob[at].to(Uint32)
            flag = Uint32(1) << (unit % Int32(32)).to(Uint32)
            literal = (mask & flag) != Uint32(0)
            if literal:
                first = blob[at + Int32(1)].to(Int32)
                index = first + cute.arch.popc(mask & (flag - Uint32(1))).to(Int32)
                offset = ld_shared_u32(meta + Int32(16)).to(Int32) // Int32(4)
                result = blob[offset + index * Int32(8) + within].to(Uint32)
        if not literal:
            offset = ld_shared_u32(meta + Int32(8)).to(Int32) // Int32(4)
            pair = blob[offset + unit * Int32(4) + within // Int32(2)].to(Uint32)
            ids = (pair >> ((within % Int32(2)) * Int32(16)).to(Uint32)) & Uint32(65535)
            palette = ld_shared_u32(meta + Int32(24))
            lo = mx_direct_scale_bytes(palette, ids & Uint32(255))
            hi = mx_direct_scale_bytes(palette, ids >> Uint32(8))
            result = lo | (hi << Uint32(4))
        return result

    @cute.jit
    def _mx_direct_codes(self, blob: cute.Tensor, offset: Int32, shared_dst: Int32,
                         lut: Int32, lane: Int32, scales: Uint32):
        at = offset // Int32(4)
        base0 = blob[at + lane * Int32(2)].to(Uint32)
        base1 = blob[at + lane * Int32(2) + Int32(1)].to(Uint32)
        flags = blob[at + Int32(64) + lane].to(Uint32)
        signs = blob[at + Int32(96) + lane // Int32(2)].to(Uint32) >> ((lane % Int32(2))*Int32(16)).to(Uint32)
        head3 = flags & Uint32(65535)
        head4 = flags >> Uint32(16)
        both = head3 & head4
        count_a = cute.arch.popc(head4).to(Uint32)
        length = count_a + cute.arch.popc(both).to(Uint32)
        prefix = mx_direct_prefix8(length)
        group = lane // Int32(8)
        if group != Int32(0):
            checkpoints = blob[at + Int32(112)].to(Uint32)
            prefix += (checkpoints >> ((group-Int32(1))*Int32(10)).to(Uint32)) & Uint32(1023)
        pos = at + Int32(113) + (prefix >> Uint32(5)).to(Int32)
        # A final zero-length vector may start at the guard itself.
        lo = blob[pos].to(Uint32)
        hi = blob[pos + (length != Uint32(0)).to(Int32)].to(Uint32)
        suffix_a = mx_direct_funnel(lo, hi, prefix & Uint32(31))
        suffix_b = suffix_a >> count_a
        for w in cutlass.range_constexpr(4):
            base = base0 if cutlass.const_expr(w < 2) else base1
            value = Uint32(0)
            for b in cutlass.range_constexpr(4):
                j = 4*w+b
                field = (base >> Uint32(4*(j%8))) & Uint32(15)
                bit3 = (head3 >> Uint32(j)) & Uint32(1)
                bit4 = (head4 >> Uint32(j)) & Uint32(1)
                two = bit3 & bit4
                rank = ((bit3 << Uint32(3)) + (bit4 << Uint32(4)) + (two << Uint32(3)) +
                        ((field & Uint32(7)) << (bit4 + two)) + (suffix_a & bit4) + ((suffix_b & two) << Uint32(1)))
                suffix_a >>= bit4
                suffix_b >>= two
                exp = (scales >> Uint32(8*(w%2)+4*(w//2)+16*(b%2))) & Uint32(15)
                magnitude = mx_direct_lookup(lut + (exp * Uint32(64) + rank).to(Int32))
                byte = magnitude | (field & Uint32(8)) | (((signs >> Uint32(j)) & Uint32(1)) << Uint32(7))
                value |= byte << Uint32(8*b)
            st_shared_u32(shared_dst + Int32(4*w), value)

    @cute.jit
    def _stage_direct_mx(self, blob: cute.Tensor, smem_base: Int32, tid: Int32, pipe: Int32,
                         tile_idx: Int32, output_n_tile: Int32):
        lut = smem_base + Int32(self.mx_direct_shared)
        meta = lut + Int32(1024)
        stage = output_n_tile * Int32(self.size_k // self.tile_k) + tile_idx
        directory = ld_shared_u32(meta).to(Int32) // Int32(4)
        lane = tid % Int32(32)
        for i in cutlass.range_constexpr(2):
            slab = Int32(8*i) + tid // Int32(32)
            tag = blob[directory + stage * Int32(16) + slab].to(Uint32)
            offset = (tag & Uint32(0xfffffff0)).to(Int32)
            p = Int32(self.tile_n // 64)
            local_k16 = slab // p
            scale_in_stage = (local_k16 // Int32(2))*p + slab % p
            scales = self._mx_direct_scale(blob, meta, stage*Int32(8)+scale_in_stage, lane)
            if (local_k16 % Int32(2) == Int32(0)) & (lane % Int32(4) == Int32(0)):
                dest = (smem_base + Int32(self.sh_s_off*16) + pipe*Int32(self.s_sh_stage*16) +
                        scale_in_stage*Int32(32) + (lane // Int32(4))*Int32(4))
                st_shared_u32(dest, scales)
            dest = self._int4_addr(smem_base, Int32(self.sh_b_off) + pipe*Int32(self.b_sh_stage) + Int32(i*256) + tid)
            if (tag & Uint32(1)) != Uint32(0):
                copy_streaming_weight(dest, get_ptr_as_int64(blob, offset // Int32(4) + lane*Int32(4)))
            else:
                self._mx_direct_codes(blob, offset, dest, lut, lane, scales)
'''


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unsupported b12x source at {old!r}")
    return source.replace(old, new)


def bind_tile(body, flat_prebound=False):
    # DGPP's MX specialization has already inserted the three-word binding
    # lookup. Select the reader once per output tile; the packed-weight
    # pipeline carries a constexpr choice down to its producer.
    prefix, _ = body.split("        if cutlass.const_expr(self.trellis_pair_dynamic):")
    call = body[body.rindex("        self._run_tile_with_pair_override("):]
    flat_call = replace_once(call, "            -1,", "            2,")
    if flat_prebound:
        prefix = replace_once(prefix, "        b_i32_flat = cute.make_tensor(", """        compact_scales = (scales_addr & Int64(1)) != Int64(0)
        scales_addr = scales_addr & Int64(-2)
        b_i32_flat = cute.make_tensor(""")
        return (prefix + "        if compact_scales:\n" + textwrap.indent(flat_call, "    ") +
                "        else:\n" + textwrap.indent(call, "    "))
    prefix = replace_once(prefix, "        b_i32_flat = cute.make_tensor(", DIRECT_BIND +
                          "        b_i32_flat = cute.make_tensor(")
    compact_call = replace_once(call, "            -1,", "            1,")
    # A W2 slab can live beyond the native W2 extent. Give the direct tensor
    # the entire blob's extent, measured before rebinding the scale pointer.
    encoded_tensor = """            b_i32_blob = cute.make_tensor(
                cute.make_ptr(Int32, payload_addr, cute.AddressSpace.gmem, assumed_align=16),
                cute.make_layout((blob_words,), stride=(1,)))
"""
    compact_call = replace_once(compact_call, "            b_i32_flat,", "            b_i32_blob,")
    return (prefix + "        if tile_record:\n" + encoded_tensor + textwrap.indent(compact_call, "    ") +
            "        elif compact_scales:\n" + textwrap.indent(flat_call, "    ") +
            "        else:\n" + textwrap.indent(call, "    "))


def stage_tile(body, flat_prebound=False):
    # Preserve routed A copies, the five-stage ring (four in the paired
    # helper), commits, waits, barriers and every downstream MMA operation.
    start = body.index("        for i in cutlass.range_constexpr(\n            0 if self.b_region_variable")
    end = body.rindex("        cute.arch.cp_async_commit_group()")
    native = body[start:end]
    if "copy_streaming_weight(" not in native or "cp_async_u64_shared_global(" not in native:
        raise ValueError("expected shipping low-retention code and packed-scale copies")
    weights, scales = native.rsplit("            if tid < Int32(self.s_sh_stage):", 1)
    # The ordinary FP4 code plane has the original aligned, fixed-stride
    # layout. Only its paired low/high exponent groups take the shorter copy.
    native = weights + """            if cutlass.const_expr(dynamic_pair_override == 2):
                if tid < Int32(self.s_sh_stage // 4):
                    group = tid * Int32(4)
                    kg = tile_idx * Int32(self.s_tb_groups) + group // Int32(self.s_sh_stride)
                    ng = output_n_tile * Int32(self.s_sh_stride) + group % Int32(self.s_sh_stride)
                    src = get_ptr_as_int64(scales_i32_flat, kg * s_gl_stride + ng)
                    dst = self._int4_addr(smem_base, Int32(self.sh_s_off) + pipe * Int32(self.s_sh_stage) + tid)
                    cp_async4_shared_global(dst, src)
            else:
""" + textwrap.indent("            if tid < Int32(self.s_sh_stage):" + scales, "    ")
    if flat_prebound:
        return body[:start] + native + body[end:]
    return (body[:start] + """        if cutlass.const_expr(dynamic_pair_override == 1):
            self._stage_direct_mx(b_i32_flat, smem_base, tid, pipe, tile_idx, output_n_tile)
        else:
""" + textwrap.indent(native, "    ") + body[end:])


def scale_registers(body, flat_prebound=False):
    before, native = body.split("        s_addr = (")
    native, ret = native.split("        return q0, q1, q2, q3, s0, s1, s2, s3")
    if "pair = ld_shared_u32(s_addr)" not in native or str(57 * 0x01010101) not in native:
        raise ValueError("expected native FP4 scale bias and observable shared load")
    # 7..10 in the native nibble plane maps to BF16 exponents 64..67
    # after b12x's E2M1 compensation. The observable u32 load must see
    # the current stage on each wrap of the asynchronous shared ring.
    compact = """        if cutlass.const_expr(dynamic_pair_override == 2):
            offset = s_sh_rd + scale_group_id * Int32(2 * self.s_sh_stride)
            addr = smem_base + Int32(self.sh_s_off * 16) + pipe * Int32(self.s_sh_stage * 16) + offset * Int32(2)
            word = ld_shared_u32(addr & Int32(-4))
            ids = (word >> ((addr & Int32(2)) * Int32(8)).to(Uint32)) & Uint32(65535)
            lanes = (ids | (ids << Uint32(8))) & Uint32(0x00ff00ff)
            base = Uint32(0x20002000)
"""
    if flat_prebound:
        compact = replace_once(compact, """            word = ld_shared_u32(addr & Int32(-4))
            ids = (word >> ((addr & Int32(2)) * Int32(8)).to(Uint32)) & Uint32(65535)""",
                               "            ids = flat_shared_ids(addr)")
    for j in range(4):
        compact += f"            s{j} = base | (((lanes >> Uint32({2*j})) & Uint32(0x00030003)) << Uint32(7))\n"
    return (before + compact + "        else:\n" + textwrap.indent("        s_addr = (" + native, "    ") +
            "        return q0, q1, q2, q3, s0, s1, s2, s3" + ret)


FLAT_INTRINSIC = '''@dsl_user_op
def flat_shared_ids(addr: Int32, *, loc=None, ip=None):
    return Uint32(llvm.inline_asm(T.i32(), [addr.ir_value(loc=loc, ip=ip)],
        "ld.volatile.shared.u16 $0, [$1];", "=r,r,~{memory}", has_side_effects=True,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))
'''


def install_reader(kernel, output, flat_prebound=False):
    source = (output / "raw_fp32_kernel_class.py").read_text()
    cls = ast.parse(source).body[0]
    lines = source.splitlines(keepends=True)
    changes = {"_run_tile": bind_tile, "_stage_k_tile_async": stage_tile,
               "_load_b_scale_registers": scale_registers}
    for node in reversed(cls.body):
        if not isinstance(node, ast.FunctionDef) or node.name not in changes:
            continue
        begin = node.body[0].lineno - 1
        body = "".join(lines[begin:node.end_lineno])
        lines[begin:node.end_lineno] = [changes.pop(node.name)(body, flat_prebound)]
    if changes:
        raise ValueError(f"missing b12x methods {changes.keys()}")
    result = "".join(lines)
    if not flat_prebound:
        result = replace_once(result, "        self.shared_words = self.shared_int4 * 4",
                          """        self.mx_direct_shared = self.shared_int4 * 16
        self.shared_words = self.shared_int4 * 4 + 264""")
    key = "dgpp_flat_prebound_v1" if flat_prebound else "dgpp_mxd1_mxf1_v1"
    result = replace_once(result, 'def __cache_key__(self) -> tuple[object, ...]:\n        return (',
                          f'def __cache_key__(self) -> tuple[object, ...]:\n        return ("{key}",')
    code = FLAT_INTRINSIC if flat_prebound else DIRECT_INTRINSICS
    intrinsics = output / "direct_codes_intrinsics.py"
    intrinsics.write_text(code)
    exec(compile(code, str(intrinsics), "exec"), kernel.__dict__)
    path = output / "direct_codes_kernel_class.py"
    path.write_text(result if flat_prebound else result + "\n" + DIRECT_STAGE)
    exec(compile(path.read_text(), str(path), "exec"), kernel.__dict__)


def export(output, routing, control=False, flat_prebound=False):
    os.environ.update(CUDA_VISIBLE_DEVICES="", CUTE_DSL_ARCH="sm_121a", B12X_COMPILE_DISK_CACHE="0")
    import torch
    import b12x.moe._shared.kernels.w4a16.kernel as kernel
    from b12x._lib.compiler import _configure_offline_compile_target
    from cuda.bindings.driver import CUstream
    from cutlass.base_dsl.compiler import HostTarget

    # Reuse the complete shipping FP4 widening, MX exponent compensation,
    # routing, split-K and slot store transformations, including paired tiles.
    driver = Path(__file__).with_name("export_b12x_moe.py")
    source = driver.read_text()
    setup, _ = source.split("props=torch.cuda.get_device_properties(0)\n")
    export_fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "export")
    flags = [str(driver), "--output", str(output), "--format", "mxfp4-nibble",
             "--pipeline-stages", "5", "--stream-weight-codes", "--nibble-decoder", "native-fp4",
             "--decode-routing", routing]
    if routing == "paired":
        flags.extend(["--paired-pipeline-stages", "4"])
    props = SimpleNamespace(multi_processor_count=48, shared_memory_per_block_optin=101376)
    namespace = {"__name__": "__main__", "__file__": str(driver), "props": props}
    with patch.object(sys, "argv", flags):
        exec(compile(setup, str(driver), "exec"), namespace)
    if flat_prebound:
        install_reader(kernel, output, flat_prebound=True)
    elif not control:
        install_reader(kernel, output)
    exec(compile(ast.get_source_segment(source, export_fn), str(driver), "exec"), namespace)
    name = "dgpp_b12x_mxfp4_flat_fp32" if flat_prebound else "dgpp_b12x_mxfp4_direct_codes_fp32"
    name += "_paired" if routing == "paired" else ""
    if control:
        name += "_control"

    _configure_offline_compile_target(0, (12, 1), 48)
    build = kernel.b12x_compile

    def cross_compile(*args, dsl_compile_options, **kwargs):
        return build(*args, dsl_compile_options=(dsl_compile_options, HostTarget("linux-aarch64")), **kwargs)

    with (patch.object(kernel, "b12x_compile", cross_compile),
          patch.object(kernel, "current_cuda_stream", lambda: CUstream(0)),
          patch.object(torch.cuda, "is_available", lambda: True),
          patch.object(torch.cuda, "current_device", lambda: 0),
          patch.object(torch.cuda, "get_device_capability", lambda device=None: (12, 1)),
          patch.object(torch.cuda, "get_device_properties", lambda device=None: props)):
        namespace["export"](name)
    with (output / (name + ".h")).open("a") as header:
        header.write("\n#define DGPP_B12X_CAPACITY 64\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--routing", choices=("grouped", "paired"), default="grouped")
    readers = parser.add_mutually_exclusive_group()
    readers.add_argument("--control", action="store_true", help="Export the unmodified shipping reader")
    readers.add_argument("--flat-prebound", action="store_true", help="Export the prebound MXF1 b12x reader")
    args = parser.parse_args()
    export(args.output, args.routing, args.control, args.flat_prebound)


if __name__ == "__main__":
    main()
