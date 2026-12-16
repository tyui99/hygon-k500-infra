# MiniCPM-o 4.5 · K500SM_AI 单卡容量对照

测量数字复述的服务延迟，不用于评估语音识别准确率。锁定 Omni 35c366d、SRT 1.0、DTK 26.04，使用已适配的独立 HCU 环境。只验证非会话、文本输出。仓库默认 ASR 服务不受影响。

## 运行

在已应用仓库 load-plugins.patch 的一次性 Omni 副本中，设置 REPO 为本分支根目录，MODEL 为本地公开模型目录。确认服务从该副本加载，并使用分配的空闲设备。启动补丁延后导入文本模式用不到的声码器，并在 worker 完成设备初始化后加载 SRT 插件。

```sh
git apply --check "$REPO/experiments/minicpm_o/startup.patch"
git apply "$REPO/experiments/minicpm_o/startup.patch"
```

每个容量独立启动，先 8 后 4。运行下一组前退出本次服务。

```sh
cap=8
sgl-omni serve --model-path "$MODEL" --model-name minicpm-o --host 127.0.0.1 \
  --port 23879 --text-only --thinker.engine.max_running_requests "$cap" \
  --thinker.engine.disable_cuda_graph false --thinker.engine.cuda_graph_backend_decode full \
  --thinker.engine.cuda_graph_max_bs_decode "$cap" --thinker.engine.cuda_graph_backend_prefill disabled \
  --thinker.factory.enable_async_decode true --thinker.engine.mem_fraction_static 0.48 \
  --thinker.engine.disable_radix_cache true
```

同机另一终端运行 `python3 "$REPO/experiments/minicpm_o/c8/stream.py"`，需 aiohttp。核对服务实际捕获桶。先预热 8 条，随后固定 C8，每轮 32 条，温度 0，上限 32 token。吞吐取 96 除以三轮总秒数，总延迟 P95 取最近秩，包含流式收尾。完整匹配按去除两端空白后的字符串比较。

|容量与桶|三轮请求/s|合计请求/s|P95 ms|完整匹配|
|---|---|---:|---:|---:|
|4 · 1/2/4|2.785 / 2.770 / 2.726|2.760|3175|96/96|
|8 · 1/2/4/8|4.588 / 4.599 / 4.617|4.601|1894|96/96|

现场探针测得平均排队从 1150 降至 21 ms，同机从入队至首次选中。容量和最大图桶一起变化，不能分离两者贡献。两组未交错，首次容量 4 的入队探针接错已排除重跑。服务退出曾有 semaphore 清理告警。整理版客户端只输出汇总，不复现内部排队探针，尚未重跑完整服务。
