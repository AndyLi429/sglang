# DeepSeek V4.1 Flash W4A8 · A3 AISBench

记录 #26 的两个场景，均以平均 TTFT < 30 s、平均 TPOT < 50 ms 判定。AISBench 使用 ShareGPT、贪婪采样（temperature=0）和 stable_stage。接受率用稳态实收草稿 token 数除以提议草稿 token 数。

混部在一台 A3 上使用 16 个逻辑 NPU。1P1D 的 Prefill 和 Decode 各使用 16 个逻辑 NPU，Router 负责转发。两个用例均开启 EPLB 和 DSpark。

- `mixed-128k-hot90` 保留 C56、seed 12345 的达标结果和启动命令。
- `pd-4k-cold` 保留 C128 的两个 seed，以及 Prefill、Decode 和 Router 启动命令。

每个跑测目录包含执行命令、AISBench 配置、原始控制台日志、黑屏 PNG、稳态指标和 AISBench 原生汇总 JSON。黑屏图由控制台日志生成，PNG 中记录了源日志 SHA-256。`metrics.csv` 汇总三次跑测。

启动与测试命令沿用原部署目录、依赖和权重路径。1P1D 启动脚本中的节点 IP 已替换为变量。先设置 `PREFILL_IP` 和 `DECODE_IP`，再在相应节点启动服务和 Router。AISBench 的 GSM8K 加载器只读取样本索引，客户端用 ShareGPT token IDs 替换请求输入。
