# K500SM_AI 单卡语音识别与解码图重放

[在线服务实测](service.md) · Qwen3-ASR-1.7B 的原生 Decode 重放、HTTP 吞吐、尾延迟和逐请求精度。

在两组共用静态 KV、预构造的注意力掩码和 BF16 权重时，只把单步 Decode 从 Python eager 改为 HIP 图重放。两边均为 PyTorch + Transformers 裸模型，未接入 Omni 服务。Omni 既有 Decode 图路径的证据见[双卡服务对照](../tp2/README.md)。两条路径的收益不能相加。

## 固定轨迹的解码器

[逐轮数据](decoder.csv) · [重放脚本](decoder.py)。取官方公开权重中的语言主干，使用 Qwen3 兼容解码器和严格的键、形状检查。固定 64 个合成前缀 token 和后续 24 个外部指定 token，固定种子 6101。每次重新填充缓存，核对缓存长度，A 表示 eager、B 表示 graph，预热后按 ABBA、BAAB 执行。表中每步耗时取每组 4 轮的中位数。图捕获只记录一次，不计入热步时。

|语言主干|batch|eager ms/步|图重放 ms/步|步时降幅|捕获 ms|
|---|---:|---:|---:|---:|---:|
|Qwen3-ASR-1.7B|1|58.09|31.74|45.35%|63.0|
|MiniCPM-o 4.5|1|83.48|80.21|3.92%|107.7|
|Qwen3-ASR-1.7B|4|55.88|33.87|39.39%|74.9|
|MiniCPM-o 4.5|4|85.40|82.37|3.54%|195.0|

每臂 4 轮，32 条计量行的全词表 logits 对参考的最大绝对差均为 0。每个形状反复使用同一组输入。Qwen3-ASR-1.7B 的多模态 RoPE 扩展字段在兼容类上有未识别告警；这里仅覆盖一维文本位置，未经过音频、视觉、TTS 或生产服务。MiniCPM-o 只节省约 3 ms/步，未达到 5% 的推广门槛。优先跟进 ASR 的逐步发射成本。

**淘汰的候选**　 在相同主干短序列的早期筛选中，手写 Triton RMSNorm 全融合使 Qwen3-ASR-1.7B 和 MiniCPM-o 的首选 token 分别改变 1/16 和 4/16。保留原生 FP32 归约与 rsqrt 后，两个主干的 logits 差值恢复为零，但 Qwen 步时约增加 6%，MiniCPM-o 仅降约 3%。两版均停止。主表只对照原生 RMSNorm。

## 真实音频

[逐条数据](asr.csv) · [贪心解码](asr.py)。使用 [Qwen3-ASR-0.6B-hf 原始权重及固定 FLEURS 子集](../asr_ddp/README.md#复现)，没有使用短程训练产生的参数。选中英文各两条留出音频，批量 1，按 en6、en7、zh6、zh7 固定顺序 ABBA。A 为直接执行，B 为重放。先与原生 `generate()` 的贪心结果比较，任一 token 不同即停；随后两臂共享静态 KV，每次重新填充，包含停止符并检查 KV 长度。四条输入只捕获同一张单步 Decode 图，位置、掩码和 token 每步写入固定缓冲区。

|热请求指标|直接执行|图重放|
|---|---:|---:|
|首 token 中位 ms|92.56|92.76|
|模型请求中位 ms|1627.34|798.94|
|8 次请求累计模型耗时 s|14.25|6.87|
|输出 token / 累计模型秒|16.42|34.04|
|首 token 后每步中位 ms|59.28|27.12|

模型请求中位耗时下降 **50.91%**。两臂各 8 次，均包含 234 个生成 token。首 token 延迟基本持平。全部 16 次与基线逐 token 一致。按[本仓归一化](../../tools/fleurs_score.py)，每条样本只记一次，两个英文样本合计 2/32 词编辑，两个中文样本合计 2/77 字符编辑。重复运行只用于比较，不能扩大质量评估分母。

**计时范围**　音频已在内存完成特征处理和搬运。从重置缓存开始，包含音频编码、预填充、逐步取 token 及 CPU 判断 EOS，截止 EOS 返回。首 token 计至首次取值。环境加载、特征预处理、图捕获、文本反解和评分均在计时外。单用户热推理的小样本诊断，不覆盖实时流、排队、网络、服务吞吐或长音频。

## 复现

同节点单张空闲 K500SM_AI，DTK 26.04、Torch 2.9 DAS、Transformers 5.19.0、BF16、eager attention。使用镜像中的 safetensors 与 soundfile，权重只从本地读取。先按[训练环境和语料步骤](../asr_ddp/README.md#复现)准备 `REPO`、`PUBLIC_AUDIO_DIR`、`MODEL_DIR`，并设置单张空闲获配的卡。

```sh
cd "${PUBLIC_AUDIO_DIR:?}" && \
  HIP_VISIBLE_DEVICES="${SINGLE_GPU:?}" CUDA_VISIBLE_DEVICES="$SINGLE_GPU" \
  python "$REPO/experiments/decode_graph/asr.py" "$MODEL_DIR"
```

复现文本回放另需[Qwen3-ASR-1.7B 的本地目录](../qkv/paired.md)与 [MiniCPM-o 4.5](../tp2/README.md) 分片 checkpoint，将对应根目录分别设为 `ASR17`、`MINI`。确认预检通过，每个模型、批量使用单独进程。输出只有计量数据和公开样本编号，避免公开原始日志。

```sh
export HIP_VISIBLE_DEVICES="${SINGLE_GPU:?}" CUDA_VISIBLE_DEVICES="$SINGLE_GPU"
for model in "${ASR17:?}" "${MINI:?}"; do
  for batch in 1 4; do
    python "$REPO/experiments/decode_graph/decoder.py" "$model" --batch "$batch" --length 64 --steps 24 || exit 1
  done
done
```

### One-row split replay on K500

[Minimal script](split_replay.py) · [Numbers in call order](split_replay.csv) · [What happened in the ASR service](drift.md)

**Question.** Can a different split count change BF16 grouped decode outputs with the request shape and inputs held fixed? Yes on this stack. This is a kernel-level precision observation. It does not evaluate a scheduler patch, cap selection, speed, or text quality.

Run in the same SGLang environment as [the online replay](service.md) with one assigned idle card visible. The script imports the grouped decode wrapper directly. It needs neither a server nor model weights. Run without `-O` to keep the checks active.

```bash
python experiments/decode_graph/split_replay.py
```

Measured on a Hygon K500, DTK 26.04, torch 2.9.0+das.opt1.dtk2604, Triton 3.5.1 (DTK build), HCU-adapted SGLang 1.0.0. For comparison the [upstream grouped path](https://github.com/sgl-project/sglang/blob/d865d66d74e83fd5b748a836d21587e93eb9d243/python/sglang/kernels/ops/attention/decode_attention.py#L851) rounds the probability operand to V's dtype on the ordinary branch. The installed source can differ from upstream. The [PR](https://github.com/sgl-project/sglang/pull/42744) changes a scheduler bound. We force the effective count here, bypassing that scheduler.

**Controls.** CPU generator with seed 6101, BF16 Q [8,16,128], K and V [656,8,128], contiguous KV positions, 82 valid positions per row, head ratio 2, page size 1, unit KV scaling and capacity 8. No sinks or logit cap. Change only the first row's split count. With 32-position alignment the tested partitions cover 82, 32+32+18 and 64+18. Other rows stay at one split. Each entry below is run twice. All four pairs had equal attention output, first-row partials and log-normalizers on repetition. The other seven rows stayed equal. The closing one-split call restored the initial output.

|Row 0 splits|Different BF16 elements vs first call / 2048|Max absolute change|Differences vs FP64 attention rounded once to BF16|Max absolute error vs unrounded FP64|
|---:|---:|---:|---:|---:|
|1|0|0|755|0.00200421|
|3|606|0.00390625|696|0.00190204|
|2|417|0.001953125|736|0.00200421|
|1 again|0|0|755|0.00200421|

**Why keep two references?** The full CPU FP64 reference evaluates the entire row from the same already-rounded Q/K/V inputs. The second reference keeps the kernel's saved FP32 partial vectors and log-normalizers and only recomputes their weighted merge in FP64. Converting the latter to BF16 reproduces all 2048 native output elements at each split count. Replacing only the final merge with higher precision therefore leaves this example split-sensitive. Three splits are closer to the full reference on both reported measures for this seed. Forcing one split is not an accuracy guarantee.

The script deliberately does not require any nonzero difference on a different device or version. Report the effective split counts, local function version, pre-reduction precision policy, repeat controls and both references. The script returns aggregate values only. The synthetic replay never runs a language head and cannot demonstrate a changed token. The ASR layer interventions used distinct inputs and are documented separately.
