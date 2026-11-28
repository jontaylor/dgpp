"""CuTe specializations for a pair of adjacent eight-row DGPP route blocks."""


def pair_method(method, body, stages):
    if method.name == "__init__":
        # Instantiate both readers with the same packed weight layout, copy
        # pipeline and CTA size. Each reader owns its shared-memory offsets.
        params = [arg.arg for arg in method.args.kwonlyargs]
        overrides = {"moe_block_size": "16", "pipeline_stages": str(stages) if stages else "min(self.stages, 4)"}
        kwargs = ", ".join(f"{p}={overrides.get(p, p)}" for p in params)
        return body + f"""
        if moe_block_size == 8:
            self.paired_reader = W4A16GemmKernel({kwargs})
            self.shared_words = max(self.shared_words, self.paired_reader.shared_words)
"""
    if method.name == "_store_tile_large_m":
        return """        if cutlass.const_expr(self.mul_topk_weights):
            dst = cute.recast_tensor(c_bf16_flat, cutlass.Float32)
            lane = tid % Int32(32)
            warp = tid // Int32(32)
            if warp < Int32(self.tb_n_warps):
                for j in cutlass.range_constexpr(4):
                    for part in cutlass.range_constexpr(8):
                        row = lane // Int32(4) + Int32(((part // 2) % 2) * 8)
                        col = output_n_tile * Int32(self.tile_n) + warp * Int32(64) + Int32(j * 16 + (part // 4) * 8 + part % 2) + (lane % Int32(4)) * Int32(2)
                        if row < block_valid_rows and col < Int32(self.size_n):
                            route = ld_shared_i32_relaxed(smem_base + Int32(self.sh_route_off * 16) + row * Int32(4))
                            slot = route + route // Int32(6)
                            dst[Int64(slot) * Int64(self.size_n) + Int64(col)] = acc0[(j * 8 + part) // _SCALAR_ACC_FRAGMENT_WIDTH][(j * 8 + part) % _SCALAR_ACC_FRAGMENT_WIDTH] * global_scale_f32
            cute.arch.sync_threads()
            return
""" + body
    if method.name != "_run_persistent_gemm":
        return body
    # Leave the split-K tail on its original schedule and lock slots. Both
    # projections use the same route packet but have different tail boundaries.
    anchor = "                    if expert_idx >= Int32(0):\n"
    if body.count(anchor) != 1:
        raise RuntimeError("unsupported b12x tile scheduler")
    start = body.index(anchor)
    call = body[start + len(anchor):body.index("\n\n", start)]
    paired_call = call.replace("self._run_tile(", "self.paired_reader._run_tile(").replace(
        "                            packed_route_indices,", "                            pair_routes,"
    ).replace("                            route_block_idx,", "                            Int32(0),")
    dispatch = """                    pair_role = Int32(0)
                    if expert_idx >= Int32(0) and in_tail_region == Int32(0):
                        first = route_block_idx
                        # At the left edge use index zero for the lookbehind.
                        while (first > Int32(0)) & (block_expert_ids[first - (first > Int32(0)).to(Int32)] == expert_idx):
                            first -= Int32(1)
                        if ((route_block_idx - first) % Int32(2)) == Int32(1):
                            pair_role = Int32(2)
                        elif work_mn_tile + n_tiles < global_mn_tiles - tail_mn_tiles:
                            if block_expert_ids[route_block_idx + Int32(1)] == expert_idx:
                                pair_role = Int32(1)
                    if pair_role == Int32(1):
                        pair_routes = cute.make_tensor(packed_route_indices.iterator + route_block_idx * Int32(8), cute.make_layout((16,)))
""" + paired_call + "\n                    elif expert_idx >= Int32(0) and pair_role == Int32(0):\n" + call
    return body.replace(anchor + call, dispatch)
