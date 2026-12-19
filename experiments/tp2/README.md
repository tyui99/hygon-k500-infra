# MiniCPM-o 4.5 · K500SM_AI TP1/TP2 对照

使用公开 openbmb/MiniCPM-o-4_5 checkpoint revision `fb09628e98b1f55d8d5b863e0eccfcdd11bff499`，BF16 checkpoint、Omni 35c366d、SGLang 1.0.0、DTK 26.04、厂商 PyTorch 2.9，同一节点 64 GiB 级 K500SM_AI。仅非会话、文本输出（包括音频转写），不含语音合成。模型服务基于 [已有兼容环境](../minicpm_o/README.md)，保留同一份 lazy vocoder import / 插件初始化补丁。实机还保留一次性 async 调度路径诊断打印，所有臂一致。

## 服务启动

在与前文一致的独立适配工作树中，设置物理卡可见范围，确认卡空闲。例如单卡使用物理 0，双卡使用物理 0、1。将预处理、图片和音频编码放在第一个设备的 pipeline 进程，Thinker 在独立进程中，声明每阶段总显存配额以符合 Omni 共享卡拓扑检查。TP1 与 TP2 使用相同 stage 进程配置、请求容量与模型权重，TP2 禁用 HCU 不适用的 custom all-reduce 路径，使用 RCCL（SGLang PyNccl 日志报告 2.22.3）。

```bash
# TP1
export HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
tp=(--thinker.tp_size 1 --thinker.gpu 0)

# TP2（复测时替换以上两行）
# export HIP_VISIBLE_DEVICES=0,1 CUDA_VISIBLE_DEVICES=0,1
# tp=(--thinker.tp_size 2 --thinker.gpu '[0,1]' --thinker.engine.disable_custom_all_reduce true)

export SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=false
sgl-omni serve --model-path "$MODEL" --model-name minicpm-o --host 127.0.0.1 \
  --port 23879 --text-only --thinker.process thinker "${tp[@]}" \
  --preprocessing.gpu_memory_fraction 0.02 --audio_encoder.gpu_memory_fraction 0.12 \
  --image_encoder.gpu_memory_fraction 0.12 --thinker.gpu_memory_fraction 0.60 \
  --thinker.engine.max_running_requests 4 --thinker.engine.mem_fraction_static 0.48 \
  --thinker.engine.disable_cuda_graph false --thinker.engine.cuda_graph_backend_decode full \
  --thinker.engine.cuda_graph_max_bs_decode 4 --thinker.engine.cuda_graph_backend_prefill disabled \
  --thinker.factory.enable_async_decode true --thinker.engine.disable_radix_cache true
```

图关闭的对照将 disable_cuda_graph 改成 true、cuda_graph_backend_decode 改成 disabled。每臂都在新服务进程运行，运行结束退出服务。图桶 1、2、4；所有臂启用 Async Decode，不能据此单独归因 GPU 计算通信重叠。

## 客户端和质量指标

在已按 [FLEURS 公开子集准备](../../results/encoder/README.md) 的 16 条音频目录内运行，分别 8 条中文和英文。输入 meta 包含参考文本，仅保留在本地。文本任务采用 16 条不同的数字复述提示，temperature=0、max_tokens=96。每个服务先做 text、zh、en 预热各一条，测 C1 与 C4，每档 16 个文本请求及每种语言 8 个 ASR 请求（64 次计量请求/服务）。文本按目标字符串精确匹配，ASR 用仓库内已有 FLEURS 归一化与编辑距离。请求开始时间在并发信号量内，计入 HTTP 及服务等待；吞吐用整个负载墙钟时间计算。流式 TTFT 用收到第一段非空文本的时间，P95 为样本 nearest-rank P95，token/s 用服务返回的 completion_tokens 计数。原始本地 JSON 含转写摘要，可按相同任务、并发及样本 ID 比较；公开 CSV 仅聚合，无原始文本、音频与摘要。

```bash
PYTHONPATH="$REPO/tools:$PYTHONPATH" python "$REPO/experiments/tp2/bench.py" --url http://127.0.0.1:23879
```

## 实机结果

顺序 B1（TP2 图开）、A1、A2（TP1 图开）、E1（TP2 图关）、B2（TP2 图开）。启动时读取同一公开 BF16 checkpoint，KV dtype BF16。5 个服务共 320 次计量请求全部完成，图开 TP1/TP2 各两场，图关仅一场，属于带重复的诊断对照。期间先完成 DDP 代理实验再开始 A1；B1 的加载阶段和单卡训练有短暂重叠，正式计量期间单卡训练已退出。

[逐场数据](runs.csv) · [配对计数](paired.csv) · [启动与运行路径记录](startup.csv)。以下 TP1、TP2 图开取两个 run 的均值，P95 是逐 run P95 的均值，图关为 E1。

|负载|指标|TP1 开图|TP2 开图|TP2 关图|
|---|---|---:|---:|---:|
|文本 C1|token/s|18.72|27.19|12.27|
|文本 C1|P95 s|2.642|1.762|3.915|
|文本 C4|token/s|58.36|94.46|47.12|
|文本 C4|P95 s|3.283|2.044|4.073|
|文本 C4|TTFT P95 s|0.347|0.236|0.203|
|中文 C4|请求/s|1.977|2.947|1.554|
|英文 C4|请求/s|1.395|2.187|1.108|

TP2 图开 C4 文本吞吐相对 TP1 为 1.62×，token/s 每卡约 47.23，对比 TP1 58.36，扩展效率约 81%。图关时 TP2 慢于 TP1 图开；TP2 图开吞吐约为图关的 2.00×，首次输出延迟却略高于图关。两个 rank 的进程映射在 B2 实测均加载 librccl.so.1.0。服务日志确认图开启臂存在 cuda graph: True 的 Decode batch，图关闭臂只有 False；日志条数是周期性报告采样，不能作为逐 token replay 次数。Async Decode 的 launch/resolve 路径均有一次性确认。

### 精度

所有配置的 16 条文本在两个并发档全部准确复述，中文 8 条均配对一致（18/242 CER 错误，7.44%）。英文 8 条的分母为 202 个词。

|配置|C1 错误数|C4 错误数|
|---|---|---|
|TP1 图开|8、8|11、8|
|TP2 图开|5、5|9、9|
|TP2 图关|5|12|

同配置 TP1 C4 有 1/8 条归一化转写变化，TP2 图开两次 0/8。跨 TP1/TP2 C1 有 1/8、C4 有 2–3/8 条变化。图开与图关 TP2 C4 有 1/8 条变化。未发现此次文本和中文质量退化，英文仅 8 个独立样本且有自然漂移，不能据此宣称总体精度改善或跨 TP 考核通过。

### 部署代价

第一次启动 TP2 被 Omni 的共享 GPU 进程 footprint 检查拒绝，声明上面的各阶段占比后成功启动。实际从预检完成到健康检查通过 TP1 227/253 s、TP2 图开 173/201 s、TP2 图关 213 s，主要包含权重读取、初始化和图捕获；没有完整 GPU 峰值显存时间序列，启动也未控制文件页缓存。适合复用了长生命周期模型服务的场景。启动性能与形状泛化需要单独验证。

再次聚合可运行：

```sh
python summarize.py "$OUT_DIR" B1="$B1_JSONL" A1="$A1_JSONL" A2="$A2_JSONL" E1="$E1_JSONL" B2="$B2_JSONL"
```
