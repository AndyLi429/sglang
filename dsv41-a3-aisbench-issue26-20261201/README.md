## A3 AISBench 达标场景复测

DeepSeek V4.1 Flash W4A8，开启 EPLB 和 DSpark。混部用 151 的 16 个逻辑 NPU，Mooncake 1P1D 用 216 Prefill 和 217 Decode，各 16 个逻辑 NPU。

AISBench 使用 ShareGPT、贪婪采样和 `stable_stage`。TTFT、TPOT 为稳态均值。下表保留每个达标场景的最高吞吐，并附 128K 并发 60 的补测结果。所有点均为 seed 12345。

| 场景 | TTFT / TPOT 上限 | 并发 | 稳态 tok/s | TTFT | TPOT | 草稿接受率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 16K/1K，0%，混部 | 30 s / 50 ms | 60 | 807.19 | 25.41 s | 48.5 ms | 42.75% |
| 16K/1K，0%，混部 | 10 s / 20 ms | 1 | 59.11 | 3.34 s | 17.3 ms | 51.29% |
| 64K/1K，0%，混部 | 30 s / 50 ms | 3 | 53.09 | 14.38 s | 48.7 ms | 58.68% |
| 64K/1K，90%，混部 | 30 s / 50 ms | 72 | 968.71 | 26.72 s | 48.7 ms | 46.97% |
| 128K/1K，90%，混部 | 30 s / 50 ms | 56 | 798.12 | 20.95 s | 49.4 ms | 46.94% |
| 128K/1K，90%，混部 | 10 s / 20 ms | 1 | 55.72 | 3.53 s | 18.9 ms | 50.13% |
| 1M/1K，99%，混部 | 30 s / 50 ms | 2 | 48.81 | 6.62 s | 40.0 ms | 41.43% |
| 64K/1K，0%，1P1D | 30 s / 20 ms | 12 | 332.06 | 25.64 s | 19.5 ms | 48.93% |
| 128K/1K，90%，混部补测 | 30 s / 50 ms | 60 | 783.20 | 26.51 s | 49.4 ms | 40.63% |

| 场景 | 启动命令 | AISBench 测试脚本 | 黑屏 |
| --- | --- | --- | --- |
| 16K/1K，0%，混部 · C60 | [launch.sh](mixed-16k-cold-50/launch.sh) | [bench.sh](mixed-16k-cold-50/bench.sh) | [PNG](mixed-16k-cold-50/bench.black.png) |
| 16K/1K，0%，混部 · C1 | [launch.sh](mixed-16k-cold-20/launch.sh) | [bench.sh](mixed-16k-cold-20/bench.sh) | [PNG](mixed-16k-cold-20/bench.black.png) |
| 64K/1K，0%，混部 · C3 | [launch.sh](mixed-64k-cold-50/launch.sh) | [bench.sh](mixed-64k-cold-50/bench.sh) | [PNG](mixed-64k-cold-50/bench.black.png) |
| 64K/1K，90%，混部 · C72 | [launch.sh](mixed-64k-hot90-50/launch.sh) | [bench.sh](mixed-64k-hot90-50/bench.sh) | [PNG](mixed-64k-hot90-50/bench.black.png) |
| 128K/1K，90%，混部 · C56 | [launch.sh](mixed-128k-hot90-50/launch.sh) | [bench.sh](mixed-128k-hot90-50/bench.sh) | [PNG](mixed-128k-hot90-50/bench.black.png) |
| 128K/1K，90%，混部 · C1 | [launch.sh](mixed-128k-hot90-20/launch.sh) | [bench.sh](mixed-128k-hot90-20/bench.sh) | [PNG](mixed-128k-hot90-20/bench.black.png) |
| 1M/1K，99%，混部 · C2 | [launch.sh](mixed-1m-hot99-50/launch.sh) | [bench.sh](mixed-1m-hot99-50/bench.sh) | [PNG](mixed-1m-hot99-50/bench.black.png) |
| 64K/1K，0%，1P1D · C12 | [prefill.sh](pd-64k-cold-20/prefill.sh) · [decode.sh](pd-64k-cold-20/decode.sh) · [router.sh](pd-64k-cold-20/router.sh) | [bench.sh](pd-64k-cold-20/bench.sh) | [PNG](pd-64k-cold-20/bench.black.png) |
| 128K/1K，90%，混部补测 · C60 | [launch.sh](mixed-128k-hot90-50-c60/launch.sh) | [bench.sh](mixed-128k-hot90-50-c60/bench.sh) | [PNG](mixed-128k-hot90-50-c60/bench.black.png) |

PD 启动脚本通过 `PREFILL_IP` 和 `DECODE_IP` 指定节点。发压脚本保留实测容器路径，复现时将模型、AISBench 环境和 ShareGPT fixture 路径映射到本机。黑屏由实测 AISBench 控制台渲染。



<details>
<summary>16K/1K，0%，混部 · C60 · 黑屏</summary>

![AISBench 黑屏](mixed-16k-cold-50/bench.black.png)

</details>

<details>
<summary>16K/1K，0%，混部 · C1 · 黑屏</summary>

![AISBench 黑屏](mixed-16k-cold-20/bench.black.png)

</details>

<details>
<summary>64K/1K，0%，混部 · C3 · 黑屏</summary>

![AISBench 黑屏](mixed-64k-cold-50/bench.black.png)

</details>

<details>
<summary>64K/1K，90%，混部 · C72 · 黑屏</summary>

![AISBench 黑屏](mixed-64k-hot90-50/bench.black.png)

</details>

<details>
<summary>128K/1K，90%，混部 · C56 · 黑屏</summary>

![AISBench 黑屏](mixed-128k-hot90-50/bench.black.png)

</details>

<details>
<summary>128K/1K，90%，混部 · C1 · 黑屏</summary>

![AISBench 黑屏](mixed-128k-hot90-20/bench.black.png)

</details>

<details>
<summary>1M/1K，99%，混部 · C2 · 黑屏</summary>

![AISBench 黑屏](mixed-1m-hot99-50/bench.black.png)

</details>

<details>
<summary>64K/1K，0%，1P1D · C12 · 黑屏</summary>

![AISBench 黑屏](pd-64k-cold-20/bench.black.png)

</details>

<details>
<summary>128K/1K，90%，混部补测 · C60 · 黑屏</summary>

![AISBench 黑屏](mixed-128k-hot90-50-c60/bench.black.png)

</details>

## AISBench 依赖

把对应的 `ais_sharegpt.py` 放进发压脚本指定的 Python 路径，使用各场景的 `models/`、`datasets/`、`data/` 目录作为配置目录。ShareGPT fixture 生成器要求原始数据集的 SHA-256 与脚本中记录的值一致。启动脚本里的模型、定制算子和容器运行树路径需要映射到已部署环境。

- [混部 AISBench 适配器](aisbench/mixed/ais_sharegpt.py)
- [PD AISBench 适配器](aisbench/pd/ais_sharegpt.py)
- [ShareGPT fixture 生成器](aisbench/sharegpt_fixture.py)
