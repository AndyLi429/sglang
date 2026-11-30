# A3 1P1D · Prefill CP4 / DP4 · 16K 与 64K 冷缓存

DeepSeek V4.1 Flash W4A8，Prefill 和 Decode 各一台 A3、各 16 个逻辑 NPU。两端使用 TP16、EP16、Mooncake、EPLB 和 DSpark。

| 角色 | Attention DP | CP | 组内 Attention TP | DeepEP |
| --- | ---: | ---: | ---: | --- |
| Prefill | 4 | 4（interleave） | 1 | normal |
| Decode | 16 | 1 | 1 | low_latency |

Prefill 的 `--chunked-prefill-size` 为 12,288，按 DP4 折算后每组是 3,072 token，与 CP1 基线的每组 chunk 一致。两端显式设置 `--disaggregation-transfer-backend mooncake`，Prefill 的四个 CP rank 都参与 KV 传输。Router 分别为 Prefill 和 Decode 选择 DP rank。DSpark block size 为 5，Decode 启用 W4A8 dispatch＋FFN 融合，EPLB 重排间隔为 4096。Decode 的图批次为 1、2、4，覆盖满载 64 个请求均匀分配到 DP16 时的每 rank 4 个请求。

已核对 A3 部署代码的 CP 参数解析和 PD rank 映射。CP4/DP4 的端到端 KV 传输及性能待在新机器上实测。压测入口会先通过 `/server_info` 核对两端的实际并行配置。

## 1. 配置新机器

把包解压到两台机器，在两端各复制并编辑 `pd.env`。

```bash
cp pd.env.example pd.env
```

填两台机器可互访的内网地址、当地的 `MODEL_PATH` 和融合运行目录。Prefill HTTP 25126、Prefill bootstrap 28126、Decode HTTP 25127 均可在配置中调整。Router 默认在 Decode 同一容器或网络命名空间内监听 `127.0.0.1:26626`。两端还需要已经配通的 Mooncake 传输网络。

运行依赖为兼容的 A3 CANN/ATB、SGLang NPU 运行时、DeepEP/Mooncake、`sgl-router`，以及带 `stable_stage`、逐请求 JSONL 和 SQLite 计时输出的 AISBench。原压测客户端使用的 AISBench 源码版本记录为 `119fcb267c80d365d30499a464135bad69093041`。需要在 Decode 上配置同一个客户端环境的 `AIS_PYTHON` 和 `AIS_BENCH_BIN`，Python 环境需有 NumPy、Requests 和 Pillow。

| 配置项 | 应指向的目录 |
| --- | --- |
| `RUNTIME_ENV` | 可选的本机运行时初始化脚本。留空时加载 `CANN_ENV` 与 `ATB_ENV`。 |
| `BASE_SGLANG_PYTHON`、`BASE_KERNEL_SITE`、`BASE_CUSTOM_OPP` | 可选的基础源码、解包 wheel 和定制算子目录。若在运行时初始化脚本中已配置，可留空。 |
| `GMM_ROOT` | GMM1 + clipped SwiGLU W4A8 运行树，内含 `runtime/python`、`kernel_site`、`gmm_opp/op_api`。 |
| `FUSION_ROOT`、`MHC_PREMIX_ROOT` | 吞吐优化与 mHC premix 对应的 Python overlay 目录，目录本身加入 `PYTHONPATH`。 |
| `MHC_COEFF_ROOT` | mHC 系数扩展根目录，内含 `opp/vendors/sgl_mhc_coeff_transformer/op_api/lib`。 |
| `MHC_COEFF_BUILD_DIR` | 可选的本机 mHC 系数扩展构建目录。原 Decode 使用预编译扩展。 |
| `DISPATCH_OPP` | Decode 上的 W4A8 dispatch＋FFN 自定义 OPP vendor 目录，原目录名为 `custom_transformer`。 |

目录包含启动和压测脚本。ShareGPT 测试输入可从本地 ZIP 复制，或用本目录的脚本生成。模型权重、CANN、容器镜像和融合算子库需要在新机器上部署。检查两端各有 16 个可用逻辑 NPU，并确认选定的服务端口可用。

## 2. 启动

在 Prefill 机器的一个终端运行。

```bash
bash launch.sh prefill 2>&1 | tee prefill.log
```

在 Decode 机器的两个终端分别运行。

```bash
bash launch.sh decode 2>&1 | tee decode.log
bash launch.sh router 2>&1 | tee router.log
```

三种角色都支持 `--dry-run` 打印实际参数。需要指定其他配置文件时，设置 `PD_CONFIG=/path/to/config`。请将这些启动日志和本次 `pd.env` 与测试结果一同保存。

## 3. 测试

## 生成 ShareGPT 测试输入

有本地压测 ZIP 时，可直接把里面的 `fixtures/` 拷到本目录。也可以在 Decode 节点用相同权重目录里的 tokenizer 生成。生成脚本会校验源数据的 SHA-256。原始数据约 673 MB，可下载一次后复用。[ShareGPT 固定版本](https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/blob/745745adf6cd15b84e4f1c4a5a051fb4304f9342/ShareGPT_V3_unfiltered_cleaned_split.json)

```bash
source ./pd.env
corpus=/path/to/ShareGPT_V3_unfiltered_cleaned_split.json
for seed in 12345 12346; do
    python3 sharegpt_fixture.py "$corpus" "$MODEL_PATH" "fixtures/16384-0-s$seed" \
        --input-len 16384 --prefix-len 0 --count 384 --seed "$seed"
    python3 sharegpt_fixture.py "$corpus" "$MODEL_PATH" "fixtures/65536-0-s$seed" \
        --input-len 65536 --prefix-len 0 --count 96 --seed "$seed"
done
```

生成输入需要 Python 3.11+、NumPy 和 Transformers。

在 Router 所在的终端环境开新窗口。默认先各压一个高并发点，再测更高并发和接近延迟门槛的低并发点。

```bash
bash bench.sh
```

| 场景 | 输入 / 输出 token | 缓存目标 | 默认并发 |
| --- | ---: | ---: | --- |
| 16K/1K | 16,384 / 1,024 | 0% | 24、32、4 |
| 64K/1K | 65,536 / 1,024 | 0% | 12、16、1 |

只跑一档或换 seed 复跑可用以下命令。

```bash
bash bench.sh --only 16k --concurrency 24
bash bench.sh --only 64k --concurrency 12
bash bench.sh --only 64k --concurrency 12 --seed 12346
```

默认 seed 为 12345。每档发压前会清空这两台压测服务的前缀缓存。正式请求使用 ShareGPT token IDs、`temperature=0`，并验证实际输入和非空输出的 token 数。AISBench 的 GSM8K 加载器只提供样本索引。

默认输出在 `runs/pd-*/`。总表是 `metrics.csv`，每档包含可回放的 AISBench 命令 `bench.sh`、`summary.json`、原始 `bench.log` 和从日志生成的 `bench.black.png`。PNG 元数据带原始日志的 SHA-256。单档回放若用于重新统计冷缓存，使用外层 `bench.sh` 重新发起并清缓存。

达标按稳态平均 TTFT < 30 s、平均 TPOT < 20 ms、实际草稿接受率 ≤ 0.90 和冷缓存判断。接受率按稳态实收草稿 token 数除以提议草稿 token 数计算。实际缓存命中率允许 0.01% 统计容差。吞吐为 AISBench `stable_stage` 的输出 tok/s。完整且超过延迟线的测量仍会写入 CSV。
