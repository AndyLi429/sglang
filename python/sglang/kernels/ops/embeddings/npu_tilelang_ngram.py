# SPDX-License-Identifier: Apache-2.0
# Adapted from DeepInfer (70081482), asc/prepare_prefill_ngram.py.
import tile_kernels
import tilelang
from tilelang.ascend import language as T


@tilelang.jit(
    out_idx=None,
    target="ascend",
    pass_configs={tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True},
)
def prepare_raw_ngram_tl(ngram: int):
    total = T.dynamic("total")
    real = T.dynamic("real")
    bs = T.dynamic("bs")
    cores = tile_kernels.get_num_vec_cores()

    @T.prim_func
    def main(
        tokens: T.Tensor((total,), "int64"),
        history: T.Tensor((bs, ngram - 1), "int64"),
        row: T.Tensor((real,), "int64"),
        starts: T.Tensor((bs,), "int64"),
        output: T.Tensor((real, ngram), "int64"),
    ):
        with T.Kernel(cores) as core:
            buf = T.alloc_shared((256, ngram), "int64")
            for tile in T.Persistent([T.ceildiv(real, 256)], cores, core, group_size=1):
                base = tile * 256
                size = T.min(256, real - base)
                with T.SimtVF(threads=256):
                    for i in T.Parallel(256):
                        if i < size:
                            q = base + i
                            seq = T.cast(row[q], "int32")
                            offset = q - T.cast(starts[seq], "int32")
                            for j in T.serial(ngram):
                                if j <= offset:
                                    buf[i, j] = tokens[q - j]
                                else:
                                    buf[i, j] = history[seq, ngram - 1 + offset - j]
                T.copy(buf[:size, :], output[base : base + size, :])

    return main
