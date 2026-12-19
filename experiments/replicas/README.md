# K500SM_AI · 双 TP1 副本与 TP2

同一节点、同两张 K500SM_AI、DTK 26.04、DAS PyTorch 2.9、Omni 35c366d 适配副本。使用上一篇 [TP1/TP2](../tp2/README.md) 的公开 BF16 MiniCPM-o 4.5（revision fb09628e98b1f55d8d5b863e0eccfcdd11bff499）、相同 tokenizer、公开 16 条 FLEURS 输入及合成文本复述任务。固定两张卡和整套服务容量 8。TP2 为一个服务，Thinker TP2、图桶 1/2/4/8；双副本每个服务一个设备、容量 4、图桶 1/2/4，各自完整编码器和 Thinker。两种方案都启用 Async Decode、关闭 radix cache、使用同一显存配额，TP2 使用 RCCL。

## 部署与复现

先选择实际获配的空闲卡，前置环境沿用 [MiniCPM-o 适配](../minicpm_o/README.md)。这里使用物理设备 0、1 作为示例。

```sh
python3.11 "$REPO/scripts/doctor.py" --runtime-only --cards 0 1
# 可选：在服务器的独立本地盘暂存公开 checkpoint 根文件。
python3.11 "$REPO/experiments/tp2/stage_checkpoint.py" "$MODEL" "$STAGED"
export K500_MODEL_DIR="$STAGED"
```

staging 只复制公开 checkpoint 的根文件，assets 目录仍引用原目录，适用于当前文本输出与 ASR 路径。脚本核对文件尺寸和 SHA-256；完整复制模型 assets、驱动或依赖不在此功能内。若已有适配环境，无需在运行时预检中强制存在 uv 等安装工具。保守地保留原始 setup 的完整预检默认行为。

分别在独立终端启动 TP2 或两个 TP1 进程。每种部署间退出上一组服务。公共启动脚本只监听 loopback，不注册服务或改动模型路径。

```sh
# TP2
bash "$REPO/experiments/tp2/serve.sh" 2 0,1 23880 8

# 双副本，每行各用一个终端，参数为 TP size、物理卡、端口、请求容量
bash "$REPO/experiments/tp2/serve.sh" 1 0 23880 4
bash "$REPO/experiments/tp2/serve.sh" 1 1 23881 4
```

客户端使用上一个实验相同归一化与样本，但扩到总 C1/C4/C8；对两个 endpoint 按每个任务内样本序号确定性 round-robin，每组共用一个全局并发信号量。每个 endpoint 预热一次文本和每种语言的 ASR，预热排除于计量。每档 16 个文本及每语种 8 个 ASR，请求集合和并发上限相同，闭环总计 96 次计量请求/场。文本精度为精确复述，ASR 是 corpus WER/CER 和归一化转写摘要配对。仅在本机保留摘要，公开汇总不含文本或音频。

```sh
# 在准备好的公开 FLEURS 音频目录中执行。TP2 只传一个 --url。
PYTHONPATH="$REPO/tools:$PYTHONPATH" python "$REPO/experiments/tp2/bench.py" \
  --url http://127.0.0.1:23880 --url http://127.0.0.1:23881 --concurrency 1 4 8
```

ABBA 顺序（A=TP2，B=双 TP1），每臂新服务进程。全部采用同一暂存 checkpoint，负载内不运行其他 GPU 训练。真实现有镜像仍运行适配副本，不代表未经补丁的上游原生支持。复测仅适用于当前小规模请求集合、容量、模型和 PCIe 节点。

## 实测

A1、B1、B2、A2 四场完成 384/384 次计量，最后一场 TP2 使用仓库整理后的 serve.sh 启动，所有臂日志验证 Decode 图路径。下表是两场均值；P95 为各场 nearest-rank P95 的均值。

|文本并发|TP2 token/s|双 TP1 token/s|TP2 TTFT P95 s|双 TP1 TTFT P95 s|TP2 E2E P95 s|双 TP1 E2E P95 s|
|---|---:|---:|---:|---:|---:|---:|
|1|26.98|19.04|0.134|0.148|1.809|2.575|
|4|94.49|69.32|0.259|0.241|2.039|2.762|
|8|168.53|117.39|0.238|0.254|2.369|3.293|

C8 中文请求/s 为 4.714 / 3.452，英文为 3.619 / 2.583（TP2 / 双 TP1），两种模式均为同两卡。该负载下 TP2 C8 的总 token/s 高 43.6%，E2E P95 降低 28.1%。按两张卡均占用、整轮文本负载估算，每千输出 token 的 GPU 秒为 11.87 / 17.04，约少 30%。实际电耗和计费未测量。C4 双副本 TTFT 略低，且两种方案的英文小样本转写存在差异。

### 精度和复测差异

192 个文本请求全部精确匹配。中文 8 个独立样本各臂各档 corpus CER 均为 18/242=7.44%，归一化转写完全匹配。英文为 8 个独立样本、202 个参考词：

|并发|TP2 错词 A1/A2|双副本错词 B1/B2|TP2 同配置变化数|双副本同配置变化数|
|---|---:|---:|---:|---:|
|1|5 / 5|8 / 8|0|0|
|4|12 / 12|9 / 5|0|1|
|8|8 / 8|9 / 8|0|2|

跨部署归一化英文转写存在 0–2/8 条变化。C4 的 TP2 英文错误率较高，不宣称精度无退化或在完整数据集上占优。负载仅为 round-robin 轮询及固定容量；没有测过动态路由、不同到达分布或大批真实用户请求。

[各场汇总](runs.csv) · [配对差异](paired.csv) · [启动与执行路径](startup.csv)。复现汇总命令：

```sh
python "$REPO/experiments/tp2/summarize.py" "$OUT_DIR" \
  A1="$A1_LOG" B1="$B1_LOG" B2="$B2_LOG" A2="$A2_LOG" --concurrency 1 4 8
```

### 暂存 checkpoint 的部署观察

同一公开 checkpoint 根文件（21 个、17.47 GiB、4 个权重 shard）复制至新工作盘，并链接原 assets；复制和文件尺寸/关键配置校验耗时 29 秒。各臂预检完成到健康检查通过约 115–121 秒，权重加载日志为 TP2 每 rank 5.37–6.11 s、双副本每模型 7.52–7.55 s。之前直接读取旧模型目录的实测 TP2 加载 46–98 s、TP1 113–143 s，整服务启动 173–253 s。这里跨实验还同时改变了服务容量，文件页缓存与主机负载未控制，不能作为严格的存储设备性能 A/B；暂存令后续重复加载显著缩短，适合本机重复部署。加速代价是额外占用约 18 GiB 暂存空间及一次复制与校验，源模型未改动。

完成全部性能实验后，用 `stage_checkpoint.py --verify-only` 对暂存的 21 个根文件逐一进行尺寸和 SHA-256 核验，全部通过。三张获配卡空闲时的 `doctor.py --runtime-only --cards 0 1 2` 也通过。
