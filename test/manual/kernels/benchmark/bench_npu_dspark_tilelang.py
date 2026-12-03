"""Run A/B through the deployed DSpark methods with the same NPU inputs."""

import argparse
import json
from itertools import permutations
from statistics import median
from unittest.mock import Mock, patch

import torch
import torch_npu  # noqa: F401

from sglang.kernels.ops.layernorm.mhc import mhc_stream_mean
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
)

switch = envs.SGLANG_OPT_NPU_DSPARK_TILELANG


def capture(fn):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = fn()
    return graph, outputs


def measure(a, b, graph=False):
    with switch.override(False):
        for _ in range(10):
            a()
    with switch.override(True):
        for _ in range(10):
            b()
    torch.npu.synchronize()
    fns = [a, b]
    keep = []
    if graph:
        for idx, fn in enumerate(fns):
            with switch.override(bool(idx)):
                g, out = capture(fn)
            keep.append((g, out))
            fns[idx] = g.replay
    samples = [[], []]
    for r in range(9):
        for idx in [0, 1] if r % 2 == 0 else [1, 0]:
            with switch.override(bool(idx)):
                start = torch.npu.Event(enable_timing=True)
                end = torch.npu.Event(enable_timing=True)
                start.record()
                for _ in range(80):
                    fns[idx]()
                end.record()
                end.synchronize()
                samples[idx].append(start.elapsed_time(end) * 1000 / 80)
    return {"a_us": median(samples[0]), "b_us": median(samples[1]), "samples": samples}


def eq(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0)


def trace_launcher(key):
    from sglang.srt.hardware_backend.npu.tilelang_dispatch import _launchers

    observed = Mock(wraps=_launchers[key])
    return patch.dict(_launchers, {key: observed}), observed


def bench_window(n, device):
    state = object.__new__(DeepseekV4AscendAttnBackend)
    state._dsv4_sliding_window_size = 128
    seq = (torch.arange(n, dtype=torch.int64, device=device) * 53 + 128) % 513
    seq[-1] = 0

    def run():
        return state._build_dspark_sparse_metadata(seq_lens=seq, block_size=5)

    with switch.override(False):
        ref = run()
    with switch.override(True):
        opt = run()
        spy, traced = trace_launcher(
            (
                seq.device,
                "speculative.dspark.npu_tilelang_window.expand_swa_index_tl",
                (256,),
            )
        )
        with spy:
            g, output = capture(run)
            traced.assert_called_once()
    for a, b in zip(ref, opt):
        eq(a, b)
    seq.copy_(torch.arange(n, device=device) * 127 + 1)
    g.replay()
    with switch.override(False):
        for a, b in zip(run(), output):
            eq(a, b)
    for mode in ("eager", "graph"):
        print(
            "RESULT",
            json.dumps(
                dict(op="window", n=n, mode=mode, **measure(run, run, mode == "graph"))
            ),
            flush=True,
        )


def bench_mean(n, device):
    x = torch.randn((n, 4, 5120), dtype=torch.bfloat16).to(device)
    a = torch.full((n, 10240), -31, device=device, dtype=x.dtype)
    b = a.clone()
    left, right = a[:, 5120:], b[:, 5120:]

    def base():
        return mhc_stream_mean(x, left)

    def opt():
        return mhc_stream_mean(x, right)

    with switch.override(False):
        base()
    with switch.override(True):
        assert opt().data_ptr() == right.data_ptr()
        spy, traced = trace_launcher(
            (
                x.device,
                "layernorm.npu_tilelang_stream_mean.dflash_input_store_tl",
                (5120, 4),
            )
        )
        with spy:
            g, _result = capture(opt)
            traced.assert_called_once()
    eq(a, b)
    x.copy_(torch.randn_like(x))
    g.replay()
    with switch.override(False):
        base()
    eq(a, b)
    with switch.override(True):
        opt()
    eq(a, b)
    # Random BF16 values rarely expose a different FP32 summation order.
    cancellation = list(permutations((2.0**30, 1.0, -(2.0**30), 1.0)))
    patterns = torch.tensor(cancellation, dtype=x.dtype, device=device)
    prefix = patterns.T.unsqueeze(0).expand(n, -1, -1)
    x[:, :, : len(patterns)] = prefix
    with switch.override(False):
        base()
    with switch.override(True):
        opt()
    eq(a, b)
    for mode in ("eager", "graph"):
        print(
            "RESULT",
            json.dumps(
                dict(op="mean", n=n, mode=mode, **measure(base, opt, mode == "graph"))
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=1)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(20261202)
    target = torch.device("npu", args.device)
    for n in [1, 16, 128]:
        bench_window(n, target)
        bench_mean(n, target)
