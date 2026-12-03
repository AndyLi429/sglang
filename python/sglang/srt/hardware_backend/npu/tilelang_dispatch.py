"""Lazy Ascend TileLang dispatch. Graphs reuse specializations built in warmup."""

from functools import cache
from importlib import import_module
from importlib.util import find_spec

import torch

from sglang.srt.environ import envs


@cache
def _available(device):
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    return (
        is_npu_arch35()
        and find_spec("tile_kernels") is not None
        and find_spec("tilelang") is not None
        and find_spec("tilelang.ascend") is not None
    )


_launchers = {}


@cache
def _get_tile_kernels_op(module, name):
    return getattr(import_module(f"tile_kernels.{module}"), name, None)


def get_tile_kernels_op(device, module, name):
    if (
        device.type == "npu"
        and envs.SGLANG_OPT_NPU_TILELANG.get()
        and not torch.compiler.is_compiling()
        and _available(device)
    ):
        return _get_tile_kernels_op(module, name)
    return None


def get_tilelang_kernel(device, path, *specialization):
    if (
        device.type != "npu"
        or not envs.SGLANG_OPT_NPU_TILELANG.get()
        or torch.compiler.is_compiling()
    ):
        return None
    key = (device, path, specialization)
    kernel = _launchers.get(key)
    if kernel is not None:
        return kernel
    if torch.npu.is_current_stream_capturing() or not _available(device):
        return None
    module, factory = path.rsplit(".", 1)
    kernel = getattr(import_module("sglang.kernels.ops." + module), factory)(
        *specialization
    )
    _launchers[key] = kernel
    return kernel
