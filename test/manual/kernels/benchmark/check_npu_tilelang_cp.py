"""950DT correctness and replay checks for CP rows, compressed slots, Engram and grammar."""

from unittest.mock import patch

import torch
import torch_npu  # noqa: F401

from sglang.srt.constrained.npu_bitmask import apply_token_bitmask
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.tilelang_dispatch import get_tilelang_kernel


def check_kernel(path, specialization, args, expected, outputs, update):
    kernel = get_tilelang_kernel(args[0].device, path, *specialization)
    assert kernel is not None
    kernel(*args)

    def check():
        for target, reference in zip(args[-outputs:], expected(*args)):
            torch.testing.assert_close(target.cpu(), reference.cpu(), rtol=0, atol=0)

    check()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        kernel(*args)
    update(args)
    graph.replay()
    check()
    print("PASS eager/replay", path, flush=True)


def main():
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    assert envs.SGLANG_OPT_NPU_TILELANG.get()

    def tensor(values, dtype=torch.int64):
        return torch.tensor(values, dtype=dtype, device=device)

    pos = tensor([0, 1, 2, 3, 129, 130, 131, -1])
    loc = tensor([0, 127, 128, 129, 4097, 8189, 1023, -1])

    def compressed_ref(p, s, *_):
        return [
            (((p.cpu() % 2) == 1) & (s.cpu() >= 128)).to(torch.int8),
            p.cpu() // 2 * 2,
            s.cpu() // 2,
        ]

    check_kernel(
        "attention.dsv4.npu_tilelang_cp.prepare_compressed_rows_tl",
        (128,),
        (
            pos,
            loc,
            pos.new_empty(8, dtype=torch.int8),
            pos.new_empty(8),
            loc.new_empty(8),
        ),
        compressed_ref,
        3,
        lambda a: a[1].add_(1),
    )

    ids = tensor([11, 12, 13, 15, 16, 17, 18, 0, 0])
    hist = tensor([[8, 9], [20, 21]])
    row = tensor([0, 0, 0, 1, 1, 1, 1])
    starts = tensor([0, 3])

    def ng_ref(ids, h, r, starts, *_):
        ans = []
        for q, seq in enumerate(r.cpu().tolist()):
            run = h.cpu()[seq].tolist() + ids.cpu()[starts.cpu()[seq] : q + 1].tolist()
            ans.append(run[-3:][::-1])
        return [torch.tensor(ans)]

    check_kernel(
        "embeddings.npu_tilelang_ngram.prepare_raw_ngram_tl",
        (3,),
        (ids, hist, row, starts, ids.new_empty((7, 3))),
        ng_ref,
        1,
        lambda a: a[1].add_(23),
    )

    from sglang.kernels.ops.speculative.dspark.commit_swa import committed_swa_locations

    cache = tensor([1, -1, 9000, 9001, 2, 4, 9002, 9003])
    mapping = tensor([100, 101, 102, 103, 104])
    lengths = tensor([2, 2])

    def committed():
        return committed_swa_locations(cache, mapping, lengths, 4)

    def expected(values):
        return tensor(values, dtype=torch.int32)

    torch.testing.assert_close(
        committed(), expected([101, 104, -1, -1, 102, 104, -1, -1])
    )
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = committed()
    lengths.copy_(tensor([0, 1]))
    graph.replay()
    torch.testing.assert_close(output, expected([-1, -1, -1, -1, 102, -1, -1, -1]))
    print("PASS eager/replay DSpark committed SWA", flush=True)

    # A/B at the same grammar entry point, with a partial final 8192-column tile.
    vocab = 8256
    bits = torch.randint(
        -(2**31), 2**31 - 1, (3, vocab // 32), device=device, dtype=torch.int32
    )
    src = torch.randn((3, vocab), device=device)
    with envs.SGLANG_OPT_NPU_TILELANG.override(False):
        ref = apply_token_bitmask(src.clone(), bits)
    out = src.clone()
    assert apply_token_bitmask(out, bits).data_ptr() == out.data_ptr()
    torch.testing.assert_close(ref, out, rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        apply_token_bitmask(out, bits)
    bits.bitwise_not_()
    out.copy_(src)
    graph.replay()
    with envs.SGLANG_OPT_NPU_TILELANG.override(False):
        ref = apply_token_bitmask(src.clone(), bits)
    torch.testing.assert_close(ref, out, rtol=0, atol=0)
    print("PASS eager/replay grammar", flush=True)

    def write_then_report_allocation_error(logits, bitmask):
        apply_token_bitmask_tl(logits, bitmask)
        raise RuntimeError("Kernel call failed: aclError 207001")

    apply_token_bitmask_tl = get_tilelang_kernel(
        device, "grammar.npu_tilelang_bitmask.apply_token_bitmask_tl", vocab
    )
    with patch(
        "sglang.srt.constrained.npu_bitmask.get_tilelang_kernel",
        return_value=write_then_report_allocation_error,
    ):
        fallback = apply_token_bitmask(src.clone(), bits)
    torch.testing.assert_close(ref, fallback, rtol=0, atol=0)
    print("PASS idempotent grammar fallback", flush=True)


def check_sglang_cp(rank, device):
    from types import SimpleNamespace as NS

    from sglang.srt.hardware_backend.npu.attention import ascend_dsv4_backend as mod
    from sglang.srt.hardware_backend.npu.tilelang_dispatch import _launchers
    from sglang.srt.layers import engram
    from sglang.srt.layers.cp.interleave import InterleaveCPStrategy

    strategy = InterleaveCPStrategy(2)
    pos = torch.tensor([5, 6, 7, 0, 1, 2, 3, 0, 0], device=device)
    meta = NS(
        total_seq_lens=7, per_rank_logical_token=[4, 3], per_rank_actual_token=[4, 4]
    )
    mode = NS(is_context_parallel_extend=lambda: True, is_target_verify=lambda: False)

    def run():
        backend = object.__new__(mod.DeepseekV4AscendAttnBackend)
        table = torch.tensor([[32, 33], [77, 78], [91, 92]], device=device)
        backend.forward_metadata = NS(block_tables=table, swa_page_table=table + 8)
        backend._dsv4_has_low_ratio = False
        backend._dsv4_has_c4 = backend._dsv4_has_c128 = False
        backend._kernel_metadata_from_parts = lambda **kw: {}
        batch = NS(
            attn_cp_metadata=meta,
            forward_mode=mode,
            positions=pos,
            input_ids=pos,
            extend_seq_lens_cpu=[3, 0, 4],
        )
        with (
            patch.object(mod, "get_cp_strategy", return_value=strategy),
            patch(
                "sglang.srt.layers.cp.base.get_parallel",
                return_value=NS(attn_cp_rank=rank),
            ),
        ):
            backend.prepare_dsv4_cp_metadata(batch)
        fm = backend.forward_metadata
        return (
            batch.dsv4_cp_local_positions,
            fm.actual_seq_lengths_kv,
            fm.block_tables,
            fm.swa_page_table,
        )

    with envs.SGLANG_OPT_NPU_TILELANG.override(False):
        baseline = run()
    for a, b in zip(baseline, run()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    h = object.__new__(engram.EngramHasher)
    torch.nn.Module.__init__(h)
    h.max_ngram_size = 3
    h.pad_id = 0
    h.image_token_id = 15
    h.token_map = torch.arange(64, device=device)
    h.multipliers = torch.tensor([[3, 5, 7]], device=device)
    h.primes = torch.tensor([[[17], [19]]], device=device)
    h.offsets = torch.tensor([[0, 17]], device=device)
    ids = torch.tensor([11, 12, 13, 15, 16, 17, 18, 0, 0], device=device)
    history = torch.tensor([[8, 9], [20, 21]], device=device)
    row = torch.tensor([0, 0, 0, 1, 1, 1, 1], device=device)
    starts = torch.tensor([0, 3], device=device)

    def engram_run():
        return h._torch_hash_ids(
            ids, pos, engram.MODE_EXTEND, history, 7, 1, row, starts
        )

    with envs.SGLANG_OPT_NPU_TILELANG.override(False):
        old = engram_run()
    new = engram_run()
    for a, b in zip(old, new):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    req = torch.tensor([0, 1], device=device)
    accepted = torch.tensor([1, 2], device=device)
    h.history = history.clone()
    h.commit_after_verify(old[1][[2, 6]].flip(1), req, accepted)
    ref = h.history.clone()
    h.history = history.clone()
    h.commit_after_verify(new[1][[2, 6]].flip(1), req, accepted)
    torch.testing.assert_close(ref, h.history, rtol=0, atol=0)

    # The V4.1 CP model retains global positions on the batch for Engram.
    # Hash the full prompt and commit from raw tokens before selecting this rank.
    batch = NS(
        positions=pos,
        forward_mode=NS(
            is_idle=lambda: False,
            is_extend=lambda: True,
            is_decode=lambda: False,
            is_target_verify=lambda: False,
        ),
        req_pool_indices=req,
        extend_seq_lens=starts.new_tensor([3, 4]),
        extend_start_loc=starts,
        extend_seq_lens_cpu=[3, 4],
        engram_history=history,
        out_cache_loc=None,
    )
    h.pad_row = 2

    def full_hash():
        h.history = torch.cat((history, history.new_zeros((1, 2))))
        return h(ids, batch), h.history.clone()

    with envs.SGLANG_OPT_NPU_TILELANG.override(False):
        reference_hash, reference_history = full_hash()
    hashed, committed = full_hash()
    torch.testing.assert_close(hashed, reference_hash, rtol=0, atol=0)
    torch.testing.assert_close(committed, reference_history, rtol=0, atol=0)
    torch.testing.assert_close(hashed, old[0], rtol=0, atol=0)

    window_backend = object.__new__(mod.DeepseekV4AscendAttnBackend)
    window_backend._dsv4_sliding_window_size = 128
    valid = ids != 0
    window_backend.forward_metadata = NS(dsv41_live_mask_buf=valid)
    fb = NS(positions=pos.clone())

    def window():
        return window_backend._dsv41_window_indices(fb)

    with envs.SGLANG_OPT_NPU_TILELANG.override(False):
        ref = [x.clone() for x in window()]
    result = window()
    for a, b in zip(ref, result):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = window()
    fb.positions.add_(130)
    valid.logical_not_()
    graph.replay()
    replay = [x.clone() for x in result]
    with envs.SGLANG_OPT_NPU_TILELANG.override(False):
        for a, b in zip(replay, window()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert any("expand_causal_swa_index_tl" in key[1] for key in _launchers)
    print(
        "PASS SGLang CP positions/page tables, Engram hash/history, window replay; rank",
        rank,
        flush=True,
    )


if __name__ == "__main__":
    import os

    if "LOCAL_RANK" in os.environ:
        rank = int(os.environ["LOCAL_RANK"])
        torch.npu.set_device(rank)
        torch.distributed.init_process_group("gloo")
        check_sglang_cp(rank, torch.device("npu", rank))
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
    else:
        main()
