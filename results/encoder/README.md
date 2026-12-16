# 音频图与混合长度并发

海光 K500SM_AI、DTK 26.04、Qwen3-ASR-0.6B、TP1。16 条公开 FLEURS 测试音频，中英各 8 条、时长 4.32–15.46 秒。原生 16 kHz 和同源上采样 48 kHz。按中英交替顺序，预热 4 次，再按并发 1、2、4 各跑两个采样率。每个配置共 100 次请求，以下比较 64 条并发输入与同组同采样率的串行结果。固定顺序的小样本诊断。

## 先核对分母

在仓库根目录运行 `python3 tools/encoder_summary.py`，末尾两行合并 cleana 和 cleanb 的两个采样率。每条请求仍与同轮、同采样率的串行输出配对。

|并发|完成 / 请求|原文不同|归一化后不同|
|---|---:|---:|---:|
|2|64 / 64|4|0|
|4|64 / 64|3|0|

共 16 条独立音频。串行对照用于检查稳定性，识别准确率另看下文的 CER 和 WER。下表带探针，不能和这两行合并。

## 如何判读

用 `python3 tools/encoder_summary.py` 复算。探针在编码前记录输入身份和 Mel，在 GPU 图前后保留张量副本，批同步后保存。按编码前身份配对，核对 Mel 和拆分后张量。所有组均成功配对。逐点相等检查只在相同数据类型与形状下解释。相对 L2 为并发和串行 Embedding 差的二范数除以串行二范数。探针改变调度，不用其时延作性能成绩。

| 顺序 | 对照 | 图前逐点相同 | 其中图后不同 | 归一化文本变化 | 截断 |
|---|---|---:|---:|---:|---:|
| base-a | 基线 | 58 | 41 | 21 | 4 |
| zero-a | 清零未使用的静态输入尾部 | 58 | 41 | 22 | 2 |
| fixed-a | 最小桶 1024 | 58 | 45 | 27 | 4 |
| fence-a | 边界复制后等当前流 | 56 | 43 | 20 | 7 |
| sync-a | 装载前及克隆后设备同步 | 58 | 43 | 25 | 2 |
| base-b | 回到基线 | 58 | 39 | 19 | 4 |

前六组共用已预热的服务，Mel 全部相同。清尾只检查未使用行，未检验全部共享工作区。同步点之间仍可能有其他线程提交任务。图前相等指活跃行一致，不能直接证明设备在回放时读到的静态输入、边界向量与内部状态一样。不能据此认定 HIP 或某个内核存在缺陷。

## 复现

在新隔离环境按首页准备源码、补丁与权重，执行 setup.sh 前先 export K100_GRAPH_BENCH=1，这会额外应用 HCU Prefill 绑定与音频重采样补丁。已有默认环境请勿覆盖。客户端使用完整 [Omni 35c366d](https://github.com/sgl-project/sglang-omni/tree/35c366dede563250d52290402ada06dacb9932f1) 根目录作为 PYTHONPATH，复用 SeedTTS 清单加载器和 vLLM 0.11.0 音频请求函数，最终事件由本仓适配器读取。服务端始终是 Omni。依赖 numpy 1.26.4、scipy 1.15.3、soundfile 0.13.1、aiohttp 3.13.5、tqdm。REPO 为本仓绝对路径。仅用可信的私有空目录，无需上传任何语音。

```bash
umask 077
base=https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data
for lang in cmn_hans_cn en_us; do
  curl -fsSL -r 0-12582911 "$base/$lang/audio/test.tar.gz" -o "$lang.gz"
  curl -fsSL "$base/$lang/test.tsv" -o "$lang.tsv"
done
curl -fsSL https://raw.githubusercontent.com/vllm-project/vllm/v0.11.0/vllm/benchmarks/lib/endpoint_request_func.py -o endpoint_request_func.py
python3 "$REPO/tools/prepare_fleurs.py"
```

仅使用前 12 MiB 归档，脚本校验文件哈希。保持同一个授权空闲卡，按首页导出 K100_WORK 与 K100_CARD。服务端和客户端在同一机器分开启动。只在独占服务上测试。

```bash
export K100_PORT=23878 K100_GRAPH_BENCH=1 K100_INLINE_AUDIO=1
bash "$REPO/scripts/runtime.sh"
# 客户端在上面的数据目录中运行，原始文件含文本，不要提交
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$REPO/tools/fleurs_pair.py" > private.log
python "$REPO/tools/redact_fleurs.py" < private.log > sanitized.json
```

探针只用于专用公开样本服务。关闭内联编码，设 K100_INLINE_AUDIO=0。在私有目录导出 EMBED_DIR，使用 `python3 tools/encoder_probe.py "$K100_WORK/src/omni/sglang_omni" "$EMBED_DIR/sglang_omni"` 建立临时副本。仅在独立 runtime.sh 副本的服务启动前将 EMBED_DIR 插入 PYTHONPATH 首位。各组启动客户端前将表中组名写入 "$EMBED_DIR/mode"，每次完整跑完再覆盖。用 `python tools/encoder_pairs.py "$EMBED_DIR/base-a" < private.log` 生成该组指标。每轮使用全新的输出目录。原始快照含可还原的音频特征，仅留在私有节点。只加载自己生成的文件。

## 单条音频编码与流对照

single-a、single-b 使用 --default-stream 构建探针，在服务启动参数增加 `--asr.factory.pre_lm_max_batch_size 1`，保持语言模型容量 4。两组各 64 次并发，Mel 和图前逐点一致，图后分别 13 和 12 条不同，归一化转写分别 6 和 5 条变化。该配置同时改变了两个因素。

进一步在同一服务里固定编码批量上限 1，使用普通探针（不加 --default-stream），以 dedicated-a、shared-a、shared-b、dedicated-b 顺序切换。dedicated 用原独立流，shared 改用设备默认流。切换时客户端上一轮已读完全部响应。没有强制固定语言模型的调度顺序。最终内联路径直接关闭独立的预编码服务，与只切流是不同的干预。

四组全部 Mel 与图前特征逐点相等，每组 64 条并发。两次独立流图后变化 45、46 条（归一化变化 17、21 条，截断 6、1 条），默认流 11、15 条（变化 5、5 条，截断 0、1 条）。中途终端连接断开，后两组经进程与日志检查后在原服务继续，间隔约一小时。只用于正确性排查。流策略会改变故障频率；默认流与语言模型实际使用的所有流是否相同未经验证，不能将结果归结为某个缺失的同步事件。

## 内联编码结果

K100_INLINE_AUDIO=1 对应 Omni 的 enable_pre_lm_encoder=false。保留音频编码器图，在语言模型路径按需计算音频特征，减少预编码与语言模型的交叠。也改变了合批与缓存路径。此配置会绕过单独的预编码服务，不适用于上面的 split_embeddings 探针。

- inline 组对回放加计数。100 次请求观察到 79 次音频图调用，Prefill 批次 63 次图执行、16 次非图执行，Decode 日志抽样 40 次图执行。图开关开启不能推出每个批次都在重放。
- cleana、cleanb 是另一次启动后的连续两轮，无张量探针。共 192 次计时，128 条并发无截断，归一化输出全部与各自同档串行相同。C4 原文有 3/64 条差异，私有端仅删除 Unicode 标点后全部相同。16 kHz C4 吞吐 7.36、7.28 req/s，48 kHz 为 6.97、7.15 req/s。
- 评分对文本做 NFKC、casefold，中文按字母数字字符，英文去标点后按空白分词。两轮中文 CER 为 27/301，英文 16 kHz WER 6/155，48 kHz 为 7/155。串行一致不代表转写无误。吞吐为 16 条除以整格墙钟秒数，含客户端开销。预生成 48 kHz 不计时。

输出文件 inline.json、cleana.json、cleanb.json 仅含公开样本编号、时长、耗时、错误分子分母和输出摘要。对照时固定代码与样本。复用上游接口不等同于官方排行榜成绩。

额外设置 K100_SINGLE_PREFILL=1 后重启，p1a 与 p1b 只允许每个 Prefill 批次接收一个新请求，多请求 Decode 仍启用。两轮 200 个 Prefill 批次和 81 个 Decode 日志样本均报告图执行，观察到 6 个编码桶捕获，未逐次计数音频回放。两轮 C4 48 kHz 吞吐降至 6.69、6.58 req/s，每轮仍有两条只差标点。故该配置只用于诊断。建议首先使用内联编码和正常合批，保留串行原文对照。

这些结论仅限本次软件栈与样本。观察到预编码并发时图后特征不稳定，不能证明某个特定 GPU 算子、驱动或内存复用是根因。内联方案未逐层记录 Embedding，不保证其他语料、流式输入或更高并发下的逐字一致性。
